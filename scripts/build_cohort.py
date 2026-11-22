"""Build Hindsight's main, metal, and excluded dataset cohorts.

Eligibility rules: docs/eligibility_rules.md
The original dataset is never modified.
"""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUTPUT = ROOT / "data" / "processed"
ANNOTATIONS = RAW / "folder_structure" / "supervisely" / "wrist" / "ann"

MAIN_COLUMNS = [
    "filestem", "patient_id", "study_number", "image_type",
    "cast", "fracture_count", "image_path", "annotation_path",
]

METAL_COLUMNS = [
    "filestem", "patient_id", "study_number", "metal",
    "cast", "fracture_count", "image_path", "annotation_path",
]

EXCLUDED_COLUMNS = [
    "filestem", "patient_id", "study_number", "failed_rule",
    "cast", "fracture_count", "image_path", "annotation_path",
]


def relative_path(path):
    """Return a path relative to the project root."""
    return path.relative_to(ROOT).as_posix()


def load_metadata():
    """Read metadata and require unique, usable identifiers."""
    with (RAW / "dataset.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    seen = set()

    for row in rows:
        stem = row["filestem"].strip()
        patient = row["patient_id"].strip()
        study = row["study_number"].strip()

        if not stem or not patient or not study:
            raise ValueError(f"Missing required metadata: {row}")

        if stem in seen:
            raise ValueError(f"Duplicate image identifier: {stem}")

        seen.add(stem)

        try:
            number = int(study)
        except ValueError as exc:
            raise ValueError(
                f"Invalid study number for {stem}: {study}"
            ) from exc

        if number < 1:
            raise ValueError(f"Invalid study number for {stem}: {number}")

        row["filestem"] = stem
        row["patient_id"] = patient
        row["study_number"] = number

    return sorted(rows, key=lambda row: row["filestem"])


def find_images():
    """Locate original PNGs and reject duplicate image identifiers."""
    images = {}

    for folder in sorted(RAW.glob("images_part*")):
        if not folder.is_dir():
            continue

        for path in sorted(folder.rglob("*.png")):
            if path.stem in images:
                raise ValueError(f"Duplicate PNG identifier: {path.stem}")

            images[path.stem] = path

    return images


def read_annotation(path):
    """Load an annotation and extract its image tags and objects."""
    with path.open(encoding="utf-8") as file:
        annotation = json.load(file)

    tags = set()

    for tag in annotation["tags"]:
        if isinstance(tag, str):
            tags.add(tag)
        else:
            tags.add(tag["name"])

    objects = annotation["objects"]

    return annotation, tags, objects


def valid_fracture_boxes(objects, width, height):
    """Check fracture box structure, coordinates, and image boundaries."""
    for obj in objects:
        if obj["classTitle"] != "fracture":
            continue

        points = obj["points"]["exterior"]

        if len(points) != 2 or any(len(p) != 2 for p in points):
            return False

        (x1, y1), (x2, y2) = points

        if not all(
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            for v in (x1, y1, x2, y2)
        ):
            return False

        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            return False

    return True


def inspect_records(rows, images):
    """Load annotations and check record validity before classification."""
    records = []

    metadata_ids = {row["filestem"] for row in rows}
    image_ids = set(images)

    annotation_ids = {
        path.stem for path in ANNOTATIONS.glob("*.json")
    }

    if metadata_ids != image_ids or metadata_ids != annotation_ids:
        raise ValueError(
            "Metadata, image, and annotation identifiers do not match. "
            f"Missing images: {len(metadata_ids - image_ids)}, "
            f"extra images: {len(image_ids - metadata_ids)}, "
            f"missing annotations: {len(metadata_ids - annotation_ids)}, "
            f"extra annotations: {len(annotation_ids - metadata_ids)}"
        )

    for index, row in enumerate(rows, start=1):
        stem = row["filestem"]
        image_path = images[stem]
        annotation_path = ANNOTATIONS / f"{stem}.json"

        # Invalid annotation structure prevents reliable metal-patient
        # identification, so stop rather than classify incorrectly.
        try:
            ann, tags, objects = read_annotation(annotation_path)
            width = ann["size"]["width"]
            height = ann["size"]["height"]
            fracture_count = sum(
                obj["classTitle"] == "fracture" for obj in objects
            )
            metal = any(
                obj["classTitle"] == "metal" for obj in objects
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(
                f"Cannot interpret annotation for {stem}: {exc}"
            ) from exc

        valid = True

        try:
            with Image.open(image_path) as image:
                image.load()  # Decode the actual image data.
                if image.size != (width, height):
                    valid = False

            if not (
                isinstance(width, int) and width > 0
                and isinstance(height, int) and height > 0
                and valid_fracture_boxes(objects, width, height)
            ):
                valid = False

        except (OSError, ValueError, UnidentifiedImageError):
            valid = False

        records.append({
            "filestem": stem,
            "patient_id": row["patient_id"],
            "study_number": row["study_number"],
            "tags": tags,
            "valid": valid,
            "metal": int(metal),
            "cast": int("cast" in tags),
            "fracture_count": fracture_count,
            "image_path": relative_path(image_path),
            "annotation_path": relative_path(annotation_path),
        })

        if index % 5000 == 0:
            print(f"Inspected {index:,}/{len(rows):,} images")

    return records


def classify_records(records):
    """Apply M1, I1-I3, and F1-F6 in their documented order."""
    patients = defaultdict(list)
    studies = defaultdict(list)

    for record in records:
        patient = record["patient_id"]
        study = record["study_number"]

        patients[patient].append(record)
        studies[(patient, study)].append(record)

    # M1: Reserve entire patients with annotated metal.
    metal_patients = {
        patient
        for patient, images in patients.items()
        if any(image["metal"] for image in images)
    }

    # Identify eligible initial examinations before considering follow-ups.
    earliest_initial = {}

    for patient, images in patients.items():
        if patient in metal_patients:
            continue

        initial_studies = [
            image["study_number"]
            for image in images
            if "initial_exam" in image["tags"]
            and "diagnosis_uncertain" not in image["tags"]
            and image["valid"]
        ]

        if initial_studies:
            earliest_initial[patient] = min(initial_studies)

    main = []
    metal_cohort = []
    excluded = []

    for record in records:
        patient = record["patient_id"]
        study = record["study_number"]
        tags = record["tags"]

        common = {
            key: record[key]
            for key in (
                "filestem", "patient_id", "study_number",
                "cast", "fracture_count",
                "image_path", "annotation_path",
            )
        }

        if patient in metal_patients:
            metal_cohort.append({
                **common,
                "metal": record["metal"],
            })
            continue

        failed_rule = None
        image_type = None

        if "initial_exam" in tags:
            # I1 is satisfied. Evaluate I2, then I3.
            if "diagnosis_uncertain" in tags:
                failed_rule = "I2"
            elif not record["valid"]:
                failed_rule = "I3"
            else:
                image_type = "initial"

        else:
            # F1 is satisfied. Evaluate F2 through F6.
            if "diagnosis_uncertain" in tags:
                failed_rule = "F2"

            elif patient not in earliest_initial:
                failed_rule = "F3"

            elif study <= earliest_initial[patient]:
                failed_rule = "F4"

            elif any(
                "initial_exam" in image["tags"]
                for image in studies[(patient, study)]
            ):
                failed_rule = "F5"

            elif not record["valid"]:
                failed_rule = "F6"

            else:
                image_type = "followup"

        if failed_rule:
            excluded.append({
                **common,
                "failed_rule": failed_rule,
            })
        else:
            main.append({
                **common,
                "image_type": image_type,
            })

    return main, metal_cohort, excluded


def write_csv(path, rows, columns):
    """Write a deterministic CSV without modifying raw data."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    print("Reading dataset metadata...")
    rows = load_metadata()
    images = find_images()

    print("Inspecting images and annotations...")
    records = inspect_records(rows, images)

    print("Applying eligibility rules...")
    main_rows, metal_rows, excluded_rows = classify_records(records)

    # Every original image must have exactly one classification.
    groups = [main_rows, metal_rows, excluded_rows]
    all_ids = [
        row["filestem"]
        for group in groups
        for row in group
    ]

    if len(all_ids) != len(records) or len(set(all_ids)) != len(records):
        raise ValueError("Cohort classification is incomplete or duplicated.")

    main_patients = {row["patient_id"] for row in main_rows}
    metal_patients = {row["patient_id"] for row in metal_rows}

    if main_patients & metal_patients:
        raise ValueError("Patient overlap between main and metal cohorts.")

    write_csv(OUTPUT / "cohort.csv", main_rows, MAIN_COLUMNS)
    write_csv(OUTPUT / "metal_cohort.csv", metal_rows, METAL_COLUMNS)
    write_csv(OUTPUT / "excluded.csv", excluded_rows, EXCLUDED_COLUMNS)

    types = Counter(row["image_type"] for row in main_rows)
    reasons = Counter(row["failed_rule"] for row in excluded_rows)

    print("\nCohort construction complete")
    print(f"Original images: {len(records):,}")
    print(f"Eligible initial: {types['initial']:,}")
    print(f"Eligible follow-up: {types['followup']:,}")
    print(f"Main cohort: {len(main_rows):,} images, "
          f"{len(main_patients):,} patients")
    print(f"Metal cohort: {len(metal_rows):,} images, "
          f"{len(metal_patients):,} patients")
    print(f"Metal-annotated images: "
          f"{sum(row['metal'] for row in metal_rows):,}")
    print(f"Excluded: {len(excluded_rows):,} images")

    print("\nExclusion counts:")
    for rule, count in sorted(reasons.items()):
        print(f"  {rule}: {count:,}")

    print(f"\nOutput directory: {relative_path(OUTPUT)}/")


if __name__ == "__main__":
    main()