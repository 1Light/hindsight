# Convert eligible 16-bit X-rays into 8-bit grayscale images using per-image percentile scaling.

import csv
import os
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
INPUT = ROOT / "data" / "processed" / "cohort.csv"
OUTPUT_DIR = ROOT / "data" / "preprocessed" / "images"


def convert_to_grayscale(image):
    """Convert a 16-bit X-ray to 8-bit grayscale using P1 and P99."""

    # Convert the image into a NumPy array of 32-bit floating-point
    # pixel values to perform the normalization calculations.
    pixels = np.asarray(image, dtype=np.float32)

    # Calculate the 1st and 99th percentiles of the current image's
    # pixel values and store them in p1 and p99.
    p1, p99 = np.percentile(pixels, [1, 99])

    # Scale pixel values between P1 and P99 to the range [0, 1].
    # Values below P1 become 0, and values above P99 become 1.
    if p99 > p1:
        scaled = np.clip((pixels - p1) / (p99 - p1), 0, 1)
    else:
        # If P1 and P99 are equal, normalize using the maximum
        # possible 16-bit pixel value (65535) to avoid division by zero.
        scaled = np.clip(pixels / 65535, 0, 1)

    # Scale the normalized pixel values to [0, 255], round them,
    # and convert them into an array of 8-bit unsigned integers.
    grayscale = np.round(scaled * 255).astype(np.uint8)

    # Convert the NumPy array back into a PIL grayscale image
    # without changing its original dimensions.
    return Image.fromarray(grayscale)


def main():

    # Load data/processed/cohort.csv into the list records,
    # where each dictionary represents one eligible image.
    with INPUT.open(newline="", encoding="utf-8") as file:
        records = list(csv.DictReader(file))

    converted = 0
    skipped = 0

    print(f"Preprocessing {len(records):,} eligible images...")

    for index, row in enumerate(records, start=1):

        # Get the absolute path of the original X-ray using
        # the image_path column in cohort.csv.
        source = ROOT / row["image_path"]

        # Construct the output image path in data/preprocessed/images/,
        # preserving the original directory structure in data/raw/.
        relative_path = source.relative_to(RAW_DIR)
        target = OUTPUT_DIR / relative_path

        # Skip images that have already been preprocessed so that
        # interrupted preprocessing can continue without starting over.
        if target.exists():
            skipped += 1
        else:

            # Load the original 16-bit X-ray and convert it into
            # an 8-bit grayscale image using per-image percentile scaling.
            with Image.open(source) as image:
                converted_image = convert_to_grayscale(image)

            target.parent.mkdir(parents=True, exist_ok=True)

            # Save the converted image to a temporary PNG file before
            # replacing the target file. This prevents partially written
            # images from being treated as completed during a later run.
            temporary = target.with_name(target.name + ".tmp")

            try:
                converted_image.save(temporary, format="PNG")
                os.replace(temporary, target)
            finally:
                # Remove the temporary file if it remains after saving.
                temporary.unlink(missing_ok=True)

            converted += 1

        # Report preprocessing progress every 500 images
        # and after the final image.
        if index % 500 == 0 or index == len(records):
            print(f"  {index:,}/{len(records):,} images processed")

    # Print the total number of newly converted and previously
    # preprocessed images for verification.
    print("\nPreprocessing complete")
    print(f"Converted: {converted:,}")
    print(f"Already present: {skipped:,}")
    print(f"Total: {converted + skipped:,}")
    print(f"Output: {OUTPUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()