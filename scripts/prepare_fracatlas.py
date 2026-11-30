# Prepare and validate the selected FracAtlas images and YOLO labels for external testing.

import csv
import json
import math
import shutil
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = ROOT / "data" / "external" / "fracatlas"
OUTPUT_DIR = ROOT / "data" / "external" / "fractatlas_wrist"
SELECTION_FILE = ROOT / "docs" / "fractatlas" / "final_selected.txt"

IMAGE_DIR = OUTPUT_DIR / "images"
LABEL_DIR = OUTPUT_DIR / "labels"


def prepare_fracatlas():
    """Prepare the fixed FracAtlas external test dataset."""

    # Load the original FracAtlas metadata and create a dictionary
    # that connects each image filename to its metadata.
    with (SOURCE_DIR / "dataset.csv").open(
        newline="", encoding="utf-8-sig"
    ) as file:
        metadata_rows = list(csv.DictReader(file))

    metadata = {row["image_id"]: row for row in metadata_rows}

    if len(metadata) != len(metadata_rows):
        raise ValueError("Duplicate image IDs in FracAtlas metadata")

    # Read the filenames selected through manual wrist screening
    # and verify that the selection contains 783 unique images.
    selected_images = [
        line.strip()
        for line in SELECTION_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if len(selected_images) != len(set(selected_images)):
        raise ValueError("Duplicate images in the selection list")

    if len(selected_images) != 783:
        raise ValueError(
            f"Expected 783 selected images, found {len(selected_images)}"
        )

    records = []
    total_boxes = 0

    # Check each selected image against the original metadata
    # and locate its image file and corresponding YOLO annotations.
    for filename in selected_images:
        if Path(filename).name != filename:
            raise ValueError(f"Invalid filename: {filename}")

        if filename not in metadata:
            raise ValueError(f"Image missing from metadata: {filename}")

        row = metadata[filename]

        if row["fractured"] not in {"0", "1"}:
            raise ValueError(f"Invalid fracture status: {filename}")

        fracture_present = int(row["fractured"])
        fracture_count = int(row["fracture_count"])

        image_folder = (
            "Fractured" if fracture_present else "Non_fractured"
        )

        image_path = SOURCE_DIR / "images" / image_folder / filename
        label_path = (
            SOURCE_DIR / "Annotations" / "YOLO"
            / f"{Path(filename).stem}.txt"
        )

        # Confirm that both files exist and the original image
        # passes Pillow's image integrity check.
        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        if not label_path.is_file():
            raise FileNotFoundError(label_path)

        with Image.open(image_path) as image:
            image.verify()

        # Read the original YOLO labels and verify that every box
        # belongs to the fracture class and lies within the image.
        labels = [
            line.strip()
            for line in label_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        for label in labels:
            values = label.split()

            if len(values) != 5 or values[0] != "0":
                raise ValueError(f"Invalid YOLO label: {filename}")

            cx, cy, width, height = map(float, values[1:])

            if not all(
                math.isfinite(value)
                for value in (cx, cy, width, height)
            ):
                raise ValueError(f"Invalid coordinates: {filename}")

            if not (
                0 < width <= 1
                and 0 < height <= 1
                and 0 <= cx - width / 2
                and cx + width / 2 <= 1
                and 0 <= cy - height / 2
                and cy + height / 2 <= 1
            ):
                raise ValueError(f"Bounding box outside image: {filename}")

        # Check that the fracture status and number of boxes
        # agree with the original dataset metadata.
        if fracture_present != int(bool(labels)):
            raise ValueError(f"Fracture status mismatch: {filename}")

        if fracture_count != len(labels):
            raise ValueError(f"Fracture count mismatch: {filename}")

        if row["multiscan"] not in {"0", "1"}:
            raise ValueError(f"Invalid multiscan value: {filename}")

        if row["hardware"] not in {"0", "1"}:
            raise ValueError(f"Invalid hardware value: {filename}")

        # Record the verified image information for preparation
        # and for the metadata file used during external evaluation.
        total_boxes += len(labels)

        records.append({
            "image_id": Path(filename).stem,
            "original_filename": filename,
            "fracture_present": fracture_present,
            "fracture_count": fracture_count,
            "multiscan": int(row["multiscan"]),
            "hardware": int(row["hardware"]),
            "source_image": image_path,
            "source_label": label_path,
        })

    # Create the output folders and ensure they contain no files
    # outside the fixed selection before preparing the dataset.
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    LABEL_DIR.mkdir(parents=True, exist_ok=True)

    expected_images = {
        row["original_filename"] for row in records
    }
    expected_labels = {
        f"{row['image_id']}.txt" for row in records
    }

    if (
        {path.name for path in IMAGE_DIR.iterdir()} - expected_images
        or {path.name for path in LABEL_DIR.iterdir()} - expected_labels
    ):
        raise ValueError(
            "The output folders contain files outside the selected dataset"
        )

    # Copy the original images and YOLO labels without changing
    # their filenames, pixel values, or bounding boxes.
    for row in records:
        shutil.copy2(
            row["source_image"],
            IMAGE_DIR / row["original_filename"],
        )
        shutil.copy2(
            row["source_label"],
            LABEL_DIR / f"{row['image_id']}.txt",
        )

    # Save the metadata needed to describe the external test dataset
    # and connect each prepared image to its original FracAtlas record.
    columns = [
        "image_id",
        "original_filename",
        "fracture_present",
        "fracture_count",
        "multiscan",
        "hardware",
    ]

    with (OUTPUT_DIR / "metadata.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for row in records:
            writer.writerow({
                column: row[column]
                for column in columns
            })

    # Save the absolute paths of the 783 prepared images in test.txt,
    # one path per line, so the shared evaluation module can load them.
    with (OUTPUT_DIR / "test.txt").open("w", encoding="utf-8") as file:
        for row in records:
            image_path = (IMAGE_DIR / row["original_filename"]).resolve()
            file.write(f"{image_path}\n")

    # Save the YOLO dataset configuration in data.yaml. Ultralytics
    # requires train and val entries, so both point to the same image list
    # for configuration compatibility only. We use only the test split
    # and never train or select models or thresholds on FracAtlas.
    config = (
        f"path: {json.dumps(str(OUTPUT_DIR.resolve()))}\n"
        "train: test.txt\n"
        "val: test.txt\n"
        "test: test.txt\n"
        "names:\n"
        "  0: fracture\n"
    )

    (OUTPUT_DIR / "data.yaml").write_text(
        config, encoding="utf-8"
    )

    # Summarize the prepared dataset and its fracture distribution.
    positive = sum(row["fracture_present"] for row in records)
    negative = len(records) - positive
    multiscan = sum(row["multiscan"] for row in records)

    print("FracAtlas External Dataset Preparation")
    print("-" * 48)
    print(f"Selected images:       {len(records):,}")
    print(f"Fracture-positive:     {positive:,}")
    print(f"Fracture-negative:     {negative:,}")
    print(f"Fracture boxes:        {total_boxes:,}")
    print(f"Multi-view images:     {multiscan:,}")
    print("Image and label checks: PASSED")
    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    prepare_fracatlas()