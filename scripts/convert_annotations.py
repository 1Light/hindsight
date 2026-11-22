# Convert Supervisely fracture bounding boxes into normalized YOLO label files.

import csv
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "preprocessed"

COHORTS = {
    "cohort.csv": (
        OUTPUT_DIR / "images",
        OUTPUT_DIR / "labels",
    ),
    "metal_cohort.csv": (
        OUTPUT_DIR / "metal_images",
        OUTPUT_DIR / "metal_labels",
    ),
}


def convert_fracture_box(obj, width, height):
    """Convert a Supervisely fracture rectangle into a YOLO label line."""

    exterior = obj["points"]["exterior"]

    if len(exterior) != 2 or any(len(point) != 2 for point in exterior):
        raise ValueError("Expected exactly two bounding-box corner points.")

    (x1, y1), (x2, y2) = exterior

    x_min, x_max = sorted((float(x1), float(x2)))
    y_min, y_max = sorted((float(y1), float(y2)))

    if not (
        0 <= x_min < x_max <= width
        and 0 <= y_min < y_max <= height
    ):
        raise ValueError(
            f"Invalid fracture box: {(x_min, y_min, x_max, y_max)}"
        )

    x_center = (x_min + x_max) / (2 * width)
    y_center = (y_min + y_max) / (2 * height)
    box_width = (x_max - x_min) / width
    box_height = (y_max - y_min) / height

    return (
        f"0 {x_center:.6f} {y_center:.6f} "
        f"{box_width:.6f} {box_height:.6f}"
    )


def convert_cohort(csv_name, image_dir, label_dir):
    """Generate one YOLO label file for every image in a cohort."""

    with (PROCESSED_DIR / csv_name).open(newline="") as file:
        records = list(csv.DictReader(file))

    images_with_fractures = 0
    images_without_fractures = 0
    total_fracture_boxes = 0
    written_paths = set()

    print(f"\nProcessing {csv_name}: {len(records):,} images")

    for index, row in enumerate(records, start=1):
        source_image = ROOT / row["image_path"]
        source_annotation = ROOT / row["annotation_path"]

        # Match label paths to the preprocessed image directory structure.
        relative_path = source_image.relative_to(RAW_DIR)
        processed_image = image_dir / relative_path
        target = (label_dir / relative_path).with_suffix(".txt")

        if not processed_image.is_file():
            raise FileNotFoundError(
                f"Preprocessed image not found: {processed_image}"
            )

        if target in written_paths:
            raise ValueError(f"Duplicate label path: {target}")

        written_paths.add(target)

        with source_annotation.open(encoding="utf-8") as file:
            annotation = json.load(file)

        width = annotation["size"]["width"]
        height = annotation["size"]["height"]

        if width <= 0 or height <= 0:
            raise ValueError(
                f"Invalid image dimensions: {source_annotation}"
            )

        fracture_objects = [
            obj for obj in annotation.get("objects", [])
            if obj.get("classTitle") == "fracture"
        ]

        try:
            lines = [
                convert_fracture_box(obj, width, height)
                for obj in fracture_objects
            ]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid fracture annotation: {source_annotation}"
            ) from error

        target.parent.mkdir(parents=True, exist_ok=True)

        # Write atomically to prevent incomplete label files.
        temporary = target.with_name(target.name + ".tmp")

        try:
            temporary.write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

        if lines:
            images_with_fractures += 1
        else:
            images_without_fractures += 1

        total_fracture_boxes += len(lines)

        if index % 500 == 0 or index == len(records):
            print(f"  {index:,}/{len(records):,} images processed")

    print(f"Images with fracture boxes: {images_with_fractures:,}")
    print(f"Images without fracture boxes: {images_without_fractures:,}")
    print(f"Total fracture boxes: {total_fracture_boxes:,}")
    print(f"Label files created: {len(written_paths):,}")

    return len(written_paths)


def main():
    total = 0

    for csv_name, (image_dir, label_dir) in COHORTS.items():
        total += convert_cohort(csv_name, image_dir, label_dir)

    print(f"\nFinished generating {total:,} YOLO label files.")


if __name__ == "__main__":
    main()