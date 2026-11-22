
# Convert eligible 16-bit X-rays into 8-bit grayscale images using per-image percentile scaling.

import csv
import os
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "preprocessed"

COHORTS = {
    "cohort.csv": OUTPUT_DIR / "images",
    "metal_cohort.csv": OUTPUT_DIR / "metal_images",
}


def convert_to_grayscale(image):
    """Convert a 16-bit X-ray to 8-bit grayscale using its own P1 and P99."""

    pixels = np.asarray(image, dtype=np.float32)
    p1, p99 = np.percentile(pixels, [1, 99])

    if p99 > p1:
        scaled = np.clip((pixels - p1) / (p99 - p1), 0, 1)
        grayscale = np.round(scaled * 255).astype(np.uint8)
    else:
        # Fall back to fixed-range scaling if the percentile range is zero.
        grayscale = np.round(
            np.clip(pixels / 65535, 0, 1) * 255
        ).astype(np.uint8)

    return Image.fromarray(grayscale)


def preprocess_cohort(csv_name, destination):
    """Preprocess one cohort without modifying the original images."""

    with (PROCESSED_DIR / csv_name).open(newline="") as file:
        records = list(csv.DictReader(file))

    converted = 0
    skipped = 0

    print(f"\nProcessing {csv_name}: {len(records):,} images")

    for index, row in enumerate(records, start=1):
        source = (ROOT / row["image_path"]).resolve()

        # Preserve source subdirectories to prevent filename collisions.
        relative_path = source.relative_to(RAW_DIR.resolve())
        target = destination / relative_path

        if target.exists():
            skipped += 1
            continue

        with Image.open(source) as image:
            converted_image = convert_to_grayscale(image)

        target.parent.mkdir(parents=True, exist_ok=True)

        # Save atomically to avoid incomplete output files.
        temporary = target.with_name(target.name + ".tmp")

        try:
            converted_image.save(temporary, format="PNG")
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

        converted += 1

        if index % 500 == 0 or index == len(records):
            print(f"  {index:,}/{len(records):,} images processed")

    print(f"Converted: {converted:,}")
    print(f"Already present: {skipped:,}")
    print(f"Total: {converted + skipped:,}")

    return len(records)


def main():
    total = 0

    for csv_name, destination in COHORTS.items():
        total += preprocess_cohort(csv_name, destination)

    print(f"\nFinished preprocessing {total:,} images.")


if __name__ == "__main__":
    main()