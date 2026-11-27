"""Build Hindsight's eligible and excluded dataset cohorts.

Eligibility rules: docs/eligibility_rules.md
The original dataset is never modified.
"""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUTPUT = ROOT / "data" / "processed"
ANNOTATIONS = RAW / "folder_structure" / "supervisely" / "wrist" / "ann"

MAIN_COLUMNS = [
    "filestem", "patient_id", "study_number", "image_type",
    "cast", "fracture_count", "image_path", "annotation_path",
]

EXCLUDED_COLUMNS = [
    "filestem", "patient_id", "study_number", "failed_rule",
    "cast", "fracture_count", "image_path", "annotation_path",
]


def relative_path(path):
    """Return a path relative to the project root."""
    # Remove the project root from the path and use forward slashes for the CSV files.
    return path.relative_to(ROOT).as_posix()


def load_metadata():
    """Read metadata and require unique, usable identifiers."""
    # Read data/raw/dataset.csv into the list rows, with one dictionary per image.
    with (RAW / "dataset.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    # Track image identifiers in a set to detect duplicate metadata rows.
    seen = set()

    # Remove surrounding whitespace from the image ID, patient ID and study number.
    for row in rows:
        stem = row["filestem"].strip()
        patient = row["patient_id"].strip()
        study = row["study_number"].strip()

        # Reject missing identifiers and duplicate image IDs before using the metadata.
        if not stem or not patient or not study:
            raise ValueError(f"Missing required metadata: {row}")

        if stem in seen:
            raise ValueError(f"Duplicate image identifier: {stem}")

        seen.add(stem)

        # Convert the study number to a positive integer so studies can be ordered numerically.
        try:
            number = int(study)
        except ValueError as exc:
            raise ValueError(
                f"Invalid study number for {stem}: {study}"
            ) from exc

        if number < 1:
            raise ValueError(f"Invalid study number for {stem}: {number}")

        # Store the cleaned identifiers and integer study number back in the row.
        row["filestem"] = stem
        row["patient_id"] = patient
        row["study_number"] = number

    # Sort by image ID so cohort construction always processes images in the same order.
    return sorted(rows, key=lambda row: row["filestem"])


def find_images():
    """Locate original PNGs and reject duplicate image identifiers."""
    # Map each image identifier (filename without .png) to its original file path.
    images = {}

    # Search the images_part* directories in data/raw/ for PNG files recursively.
    for folder in sorted(RAW.glob("images_part*")):
        if not folder.is_dir():
            continue

        for path in sorted(folder.rglob("*.png")):
            # Reject duplicate identifiers so each metadata row maps to exactly one PNG.
            if path.stem in images:
                raise ValueError(f"Duplicate PNG identifier: {path.stem}")

            images[path.stem] = path

    return images


def read_annotation(path):
    """Load an annotation and extract its image tags and objects."""
    # Load the original Supervisely JSON annotation from data/raw/folder_structure/
    # supervisely/wrist/ann/ into the dictionary annotation.
    with path.open(encoding="utf-8") as file:
        annotation = json.load(file)

    # Extract tag names into a set, whether the JSON stores them as strings or dictionaries.
    tags = set()

    for tag in annotation["tags"]:
        if isinstance(tag, str):
            tags.add(tag)
        else:
            tags.add(tag["name"])

    # Extract the list of annotated objects, including fractures and other annotation classes.
    objects = annotation["objects"]

    return annotation, tags, objects


def valid_fracture_boxes(objects, width, height):
    """Check fracture box structure, coordinates, and image boundaries."""
    # Check only fracture annotations because fractures are our sole detection class.
    for obj in objects:
        if obj["classTitle"] != "fracture":
            continue

        # Read the two opposite corners of the fracture box and require two coordinates per corner.
        points = obj["points"]["exterior"]

        if len(points) != 2 or any(len(p) != 2 for p in points):
            return False

        (x1, y1), (x2, y2) = points

        # Require finite numeric coordinates; reject booleans, NaN and infinity.
        if not all(
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            for v in (x1, y1, x2, y2)
        ):
            return False

        # Require a positive-width, positive-height box within the original image boundaries.
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            return False

    # Images with no annotated fractures also pass this check.
    return True


def inspect_records(rows, images):
    """Load annotations and check record validity before classification."""
    records = []

    # Collect image identifiers from dataset.csv, the PNG files and the annotation JSON files.
    metadata_ids = {row["filestem"] for row in rows}
    image_ids = set(images)

    annotation_ids = {
        path.stem for path in ANNOTATIONS.glob("*.json")
    }

    # Require a one-to-one correspondence between metadata rows, images and annotations.
    # Stop and report missing or extra files if the identifier sets differ.
    if metadata_ids != image_ids or metadata_ids != annotation_ids:
        raise ValueError(
            "Metadata, image, and annotation identifiers do not match. "
            f"Missing images: {len(metadata_ids - image_ids)}, "
            f"extra images: {len(image_ids - metadata_ids)}, "
            f"missing annotations: {len(metadata_ids - annotation_ids)}, "
            f"extra annotations: {len(annotation_ids - metadata_ids)}"
        )

    # Locate the original PNG and JSON annotation for each metadata row using its image ID.
    for index, row in enumerate(rows, start=1):
        stem = row["filestem"]
        image_path = images[stem]
        annotation_path = ANNOTATIONS / f"{stem}.json"

        # Read the annotation tags, objects and recorded image dimensions, and count
        # annotated fractures. Stop if this information cannot be interpreted reliably.
        try:
            ann, tags, objects = read_annotation(annotation_path)
            width = ann["size"]["width"]
            height = ann["size"]["height"]

            fracture_count = sum(
                obj["classTitle"] == "fracture" for obj in objects
            )

        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(
                f"Cannot interpret annotation for {stem}: {exc}"
            ) from exc

        # Assume the image is valid until an image or fracture-box check fails.
        valid = True

        try:
            # Decode the PNG to detect unreadable images and compare its dimensions
            # with the dimensions recorded in the JSON annotation.
            with Image.open(image_path) as image:
                image.load()

                if image.size != (width, height):
                    valid = False

            # Require positive integer image dimensions and valid fracture boxes.
            if not (
                isinstance(width, int) and width > 0
                and isinstance(height, int) and height > 0
                and valid_fracture_boxes(objects, width, height)
            ):
                valid = False

        # Mark unreadable images or invalid fracture annotations as ineligible.
        except (OSError, ValueError, KeyError, TypeError):
            valid = False

        # Store the inspected image as a dictionary in the list records, including
        # its tags, validity, cast indicator, fracture count and project-relative paths.
        records.append({
            "filestem": stem,
            "patient_id": row["patient_id"],
            "study_number": row["study_number"],
            "tags": tags,
            "valid": valid,
            "cast": int("cast" in tags),
            "fracture_count": fracture_count,
            "image_path": relative_path(image_path),
            "annotation_path": relative_path(annotation_path),
        })

        # Report inspection progress every 5,000 images.
        if index % 5000 == 0:
            print(f"Inspected {index:,}/{len(rows):,} images")

    return records


def classify_records(records):
    """Apply I1-I3 and F1-F6 to all images."""
    # Create dictionaries that group records by patient ID and by (patient ID, study number).
    patients = defaultdict(list)
    studies = defaultdict(list)

    # Add each image record to its patient group and its patient-specific study group.
    for record in records:
        patient = record["patient_id"]
        study = record["study_number"]

        patients[patient].append(record)
        studies[(patient, study)].append(record)

    # Store each patient's earliest eligible initial study number in the dictionary
    # earliest_initial. A follow-up must belong to a later study for that patient.
    earliest_initial = {}

    for patient, images in patients.items():
        # Collect study numbers of images satisfying I1 (initial_exam), I2 (no
        # diagnosis_uncertain tag) and I3 (valid image and fracture annotations).
        initial_studies = [
            image["study_number"]
            for image in images
            if "initial_exam" in image["tags"]
            and "diagnosis_uncertain" not in image["tags"]
            and image["valid"]
        ]

        if initial_studies:
            earliest_initial[patient] = min(initial_studies)

    # Keep eligible and excluded image records in separate lists for the two output CSVs.
    main = []
    excluded = []

    for record in records:
        patient = record["patient_id"]
        study = record["study_number"]
        tags = record["tags"]

        # Extract the metadata fields shared by cohort.csv and excluded.csv.
        common = {
            key: record[key]
            for key in (
                "filestem", "patient_id", "study_number",
                "cast", "fracture_count",
                "image_path", "annotation_path",
            )
        }

        # Track the first failed eligibility rule or the assigned eligible image type.
        failed_rule = None
        image_type = None

        # Apply the initial-image or follow-up rules from docs/eligibility_rules.md
        # according to whether the image has the initial_exam tag.
        if "initial_exam" in tags:
            # I1: the image has initial_exam. Exclude uncertain diagnoses (I2)
            # and invalid images or fracture boxes (I3); otherwise keep as initial.
            if "diagnosis_uncertain" in tags:
                failed_rule = "I2"

            elif not record["valid"]:
                failed_rule = "I3"

            else:
                image_type = "initial"

        else:
            # F1: the image has no initial_exam tag. Check the remaining follow-up rules in order.
            if "diagnosis_uncertain" in tags:
                failed_rule = "F2"

            # F3: require at least one eligible initial image for this patient.
            elif patient not in earliest_initial:
                failed_rule = "F3"

            # F4: require a study number greater than the earliest eligible initial study.
            elif study <= earliest_initial[patient]:
                failed_rule = "F4"

            # F5: reject untagged images from studies containing any initial_exam image.
            elif any(
                "initial_exam" in image["tags"]
                for image in studies[(patient, study)]
            ):
                failed_rule = "F5"

            # F6: require a valid image and valid fracture annotations.
            elif not record["valid"]:
                failed_rule = "F6"

            else:
                image_type = "followup"

        # Store excluded images with their first failed rule, or eligible images
        # with their assigned image type (initial or followup).
        if failed_rule:
            excluded.append({**common, "failed_rule": failed_rule})
        else:
            main.append({**common, "image_type": image_type})

    return main, excluded


def write_csv(path, rows, columns):
    """Write a deterministic CSV without modifying raw data."""
    # Create the output directory if needed before writing the CSV.
    path.parent.mkdir(parents=True, exist_ok=True)

    # Write the supplied column names and image records to the output CSV.
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    # Load the original metadata and locate all original PNG images.
    print("Reading dataset metadata...")
    rows = load_metadata()
    images = find_images()

    # Inspect all original images and their annotations before applying eligibility rules.
    print("Inspecting images and annotations...")
    records = inspect_records(rows, images)

    # Separate eligible and excluded images according to the initial and follow-up rules.
    print("Applying eligibility rules...")
    main_rows, excluded_rows = classify_records(records)

    # Every original image must appear exactly once in the outputs.
    all_ids = [row["filestem"] for row in main_rows + excluded_rows]
    if len(all_ids) != len(records) or set(all_ids) != {
        record["filestem"] for record in records
    }:
        raise ValueError("Cohort classification is incomplete or duplicated.")

    # Save eligible images to data/processed/cohort.csv and excluded images
    # with their first failed eligibility rule to data/processed/excluded.csv.
    write_csv(OUTPUT / "cohort.csv", main_rows, MAIN_COLUMNS)
    write_csv(OUTPUT / "excluded.csv", excluded_rows, EXCLUDED_COLUMNS)

    # Count eligible images by image type and excluded images by failed rule
    # for the cohort construction summary.
    image_types = Counter(row["image_type"] for row in main_rows)
    exclusion_reasons = Counter(row["failed_rule"] for row in excluded_rows)

    print("\nCohort construction complete")
    print(f"Original images: {len(records):,}")
    print(f"Eligible initial: {image_types['initial']:,}")
    print(f"Eligible follow-up: {image_types['followup']:,}")
    print(f"Eligible images: {len(main_rows):,}")
    print(f"Eligible patients: {len({row['patient_id'] for row in main_rows}):,}")
    print(f"Excluded images: {len(excluded_rows):,}")

    print("\nExclusion counts:")
    for rule, count in sorted(exclusion_reasons.items()):
        print(f"  {rule}: {count:,}")

    print(f"\nOutput directory: {relative_path(OUTPUT)}/")


if __name__ == "__main__":
    main()