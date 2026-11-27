# Convert Supervisely fracture bounding boxes into normalized YOLO label files.

import csv
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
INPUT = ROOT / "data" / "processed" / "cohort.csv"
IMAGE_DIR = ROOT / "data" / "preprocessed" / "images"
LABEL_DIR = ROOT / "data" / "preprocessed" / "labels"


def convert_fracture_box(obj, width, height):
    """Convert a Supervisely fracture rectangle into a YOLO label line."""

    (x1, y1), (x2, y2) = obj["points"]["exterior"]

    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Invalid fracture box: {(x1, y1, x2, y2)}")

    x_center = (x1 + x2) / (2 * width)
    y_center = (y1 + y2) / (2 * height)
    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height

    return (
        f"0 {x_center:.6f} {y_center:.6f} "
        f"{box_width:.6f} {box_height:.6f}"
    )


def main():
    with INPUT.open(newline="", encoding="utf-8") as file:
        records = list(csv.DictReader(file))

    images_with_fractures = 0
    images_without_fractures = 0
    total_fracture_boxes = 0

    print(f"Converting annotations for {len(records):,} eligible images...")

    for index, row in enumerate(records, start=1):
        source_image = ROOT / row["image_path"]
        source_annotation = ROOT / row["annotation_path"]

        # Preserve the original directory structure.
        relative_path = source_image.relative_to(RAW_DIR)
        processed_image = IMAGE_DIR / relative_path
        target = (LABEL_DIR / relative_path).with_suffix(".txt")

        if not processed_image.is_file():
            raise FileNotFoundError(
                f"Preprocessed image not found: {processed_image}"
            )

        with source_annotation.open(encoding="utf-8") as file:
            annotation = json.load(file)

        width = annotation["size"]["width"]
        height = annotation["size"]["height"]

        # Convert only fracture annotations.
        lines = [
            convert_fracture_box(obj, width, height)
            for obj in annotation["objects"]
            if obj["classTitle"] == "fracture"
        ]

        # Verify consistency with the eligible cohort.
        if len(lines) != int(row["fracture_count"]):
            raise ValueError(
                f"Fracture count mismatch: {source_annotation}"
            )

        target.parent.mkdir(parents=True, exist_ok=True)

        # Save atomically to prevent incomplete label files.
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

    print("\nAnnotation conversion complete")
    print(f"Images with fracture boxes: {images_with_fractures:,}")
    print(f"Images without fracture boxes: {images_without_fractures:,}")
    print(f"Total fracture boxes: {total_fracture_boxes:,}")
    print(f"Label files created: {len(records):,}")
    print(f"Output: {LABEL_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()