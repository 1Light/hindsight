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

    # Extract the top-left and bottom-right coordinates of the fracture
    # bounding box from the Supervisely annotation object.
    (x1, y1), (x2, y2) = obj["points"]["exterior"]

    # Ensure the bounding box has a positive width and height
    # and lies entirely within the image boundaries.
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Invalid fracture box: {(x1, y1, x2, y2)}")

    # Convert the corner coordinates into center coordinates, width,
    # and height. Normalize them by the original image dimensions
    # so that all four values are between 0 and 1.
    x_center = (x1 + x2) / (2 * width)
    y_center = (y1 + y2) / (2 * height)
    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height

    # Return a YOLO annotation line containing the class ID (0 for fracture)
    # followed by the four normalized bounding box values.
    return (
        f"0 {x_center:.6f} {y_center:.6f} "
        f"{box_width:.6f} {box_height:.6f}"
    )


def main():

    # Load data/processed/cohort.csv into the list records,
    # where each dictionary represents one eligible image.
    with INPUT.open(newline="", encoding="utf-8") as file:
        records = list(csv.DictReader(file))

    images_with_fractures = 0
    images_without_fractures = 0
    total_fracture_boxes = 0

    print(f"Converting annotations for {len(records):,} eligible images...")

    for index, row in enumerate(records, start=1):

        # Get the absolute paths of the original image and its
        # Supervisely JSON annotation using the paths in cohort.csv.
        source_image = ROOT / row["image_path"]
        source_annotation = ROOT / row["annotation_path"]

        # Preserve the original image directory structure when determining
        # the preprocessed image path in data/preprocessed/images/
        # and the YOLO label path in data/preprocessed/labels/.
        # Replace the image's .png extension with .txt for the label file.
        relative_path = source_image.relative_to(RAW_DIR)
        processed_image = IMAGE_DIR / relative_path
        target = (LABEL_DIR / relative_path).with_suffix(".txt")

        # Ensure the corresponding preprocessed image exists before
        # creating its YOLO annotation file.
        if not processed_image.is_file():
            raise FileNotFoundError(
                f"Preprocessed image not found: {processed_image}"
            )

        # Load the original Supervisely JSON annotation into
        # the dictionary annotation.
        with source_annotation.open(encoding="utf-8") as file:
            annotation = json.load(file)

        # Extract the original image dimensions from the annotation
        # for normalizing the fracture bounding box coordinates.
        width = annotation["size"]["width"]
        height = annotation["size"]["height"]

        # Convert only fracture objects into YOLO annotation lines
        # and store them in the list lines. Ignore all other object classes.
        lines = [
            convert_fracture_box(obj, width, height)
            for obj in annotation["objects"]
            if obj["classTitle"] == "fracture"
        ]

        # Ensure the number of converted fracture boxes matches
        # the fracture_count recorded for this image in cohort.csv.
        if len(lines) != int(row["fracture_count"]):
            raise ValueError(
                f"Fracture count mismatch: {source_annotation}"
            )

        target.parent.mkdir(parents=True, exist_ok=True)

        # Write the annotation lines to a temporary file before replacing
        # the target label file. This prevents partially written label files
        # if the conversion is interrupted.
        temporary = target.with_name(target.name + ".tmp")

        try:
            # Write one fracture annotation per line. If the image has
            # no annotated fractures, create an empty label file.
            temporary.write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )
            os.replace(temporary, target)

        finally:
            # Remove the temporary file if it remains after the write operation.
            temporary.unlink(missing_ok=True)

        # Count images with and without annotated fractures,
        # and accumulate the total number of converted fracture boxes.
        if lines:
            images_with_fractures += 1
        else:
            images_without_fractures += 1

        total_fracture_boxes += len(lines)

        # Report progress every 500 images and after the final image.
        if index % 500 == 0 or index == len(records):
            print(f"  {index:,}/{len(records):,} images processed")

    # Print a summary of the converted annotations for verification.
    print("\nAnnotation conversion complete")
    print(f"Images with fracture boxes: {images_with_fractures:,}")
    print(f"Images without fracture boxes: {images_without_fractures:,}")
    print(f"Total fracture boxes: {total_fracture_boxes:,}")
    print(f"Label files created: {len(records):,}")
    print(f"Output: {LABEL_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()