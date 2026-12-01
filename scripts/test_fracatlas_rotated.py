# Evaluate all 18 trained models on FracAtlas wrist images rotated by 180 degrees.

import json
from pathlib import Path

from PIL import Image

import test_fracatlas as evaluator


ROOT = Path(__file__).resolve().parents[1]

SOURCE_DIR = ROOT / "data" / "external" / "fractatlas_wrist"
OUTPUT_DIR = ROOT / "data" / "external" / "fracatlas_rotated"
RESULTS_DIR = ROOT / "results" / "fracatlas_rotated"

IMAGE_DIR = OUTPUT_DIR / "images"
LABEL_DIR = OUTPUT_DIR / "labels"

EXPERIMENTS = ["A", "B", "C", "D", "E", "F"]
SEEDS = [17, 29, 43]


def prepare_dataset():
    """Rotate external wrist images and their annotations by 180 degrees."""

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    LABEL_DIR.mkdir(parents=True, exist_ok=True)

    source_images = sorted(
        (SOURCE_DIR / "images").glob("*.jpg")
    )

    if len(source_images) != 783:
        raise ValueError(f"Expected 783 images, found {len(source_images)}")

    image_paths = []
    positive_images = 0
    total_boxes = 0

    for source_image in source_images:

        source_label = (
            SOURCE_DIR / "labels" / f"{source_image.stem}.txt"
        )

        target_image = IMAGE_DIR / f"{source_image.stem}.png"
        target_label = LABEL_DIR / source_label.name

        if not source_label.is_file():
            raise FileNotFoundError(source_label)

        # Rotate the image only if it has not already been prepared.
        if not target_image.is_file():
            with Image.open(source_image) as image:
                rotated_image = image.transpose(
                    Image.Transpose.ROTATE_180
                )
                rotated_image.save(target_image)

        # Load the original YOLO bounding box annotations.
        annotations = [
            line for line in source_label.read_text().splitlines()
            if line.strip()
        ]

        rotated_annotations = []

        # Rotate bounding box centers while preserving width and height.
        for annotation in annotations:

            class_id, cx, cy, width, height = annotation.split()

            rotated_cx = 1 - float(cx)
            rotated_cy = 1 - float(cy)

            rotated_annotations.append(
                f"{class_id} {rotated_cx:.10f} "
                f"{rotated_cy:.10f} {width} {height}"
            )

        # Save the rotated annotations, including empty files.
        target_label.write_text(
            "\n".join(rotated_annotations) +
            ("\n" if rotated_annotations else "")
        )

        image_paths.append(str(target_image.resolve()))

        positive_images += int(bool(annotations))
        total_boxes += len(annotations)

    # Verify that dataset composition remains unchanged.
    assert len(image_paths) == 783
    assert len(image_paths) == len(set(image_paths))
    assert positive_images == 207
    assert total_boxes == 254

    # Create the test image list.
    (OUTPUT_DIR / "test.txt").write_text(
        "\n".join(image_paths) + "\n"
    )

    # Create the YOLO dataset configuration.
    config = (
        f"path: {json.dumps(str(OUTPUT_DIR.resolve()))}\n"
        "train: test.txt\n"
        "val: test.txt\n"
        "test: test.txt\n"
        "names:\n"
        "  0: fracture\n"
    )

    (OUTPUT_DIR / "data.yaml").write_text(config)

    # Summarize the rotated external dataset.
    print("\n--- ROTATED FRACATLAS WRIST DATASET ---")
    print(f"Total images: {len(image_paths)}")
    print(f"Images with fractures: {positive_images}")
    print(f"Images without fractures: {len(image_paths) - positive_images}")
    print(f"Total annotated fractures: {total_boxes}")
    print("Rotation: 180 degrees")


def main():
    # Prepare the rotated external dataset.
    prepare_dataset()

    # Redirect the existing evaluator to the rotated dataset.
    evaluator.FRACATLAS_DATASET = OUTPUT_DIR / "data.yaml"
    evaluator.OUTPUT_ROOT = RESULTS_DIR

    images = evaluator.get_images(
        evaluator.FRACATLAS_DATASET, "test"
    )

    # Display the experimental configuration.
    print("\n--- ROTATED FRACATLAS EXTERNAL TESTING ---")
    print(f"Experiments: {EXPERIMENTS}")
    print(f"Seeds: {SEEDS}")
    print(f"Test images: {len(images)}")
    print("Threshold selection: Frozen from internal validation")
    print(f"Output directory: {RESULTS_DIR}")

    # Evaluate all six experiments across three seeds.
    for experiment in EXPERIMENTS:
        for seed in SEEDS:

            run_name = f"{experiment}_seed{seed}"
            output_dir = RESULTS_DIR / run_name
            metrics_path = output_dir / "metrics.json"

            # Check whether all required evaluation files already exist.
            required_files = [
                "metrics.json",
                "curves.json",
                "confusion.json",
                "predictions.jsonl"
            ]

            if all(
                (output_dir / filename).is_file()
                for filename in required_files
            ):
                print(f"\nSkipping completed run: {run_name}")
                continue

            # Evaluate the model using its frozen validation threshold.
            evaluator.test_run(experiment, seed, images)

            # Update the dataset description in the saved metrics.
            metrics = json.loads(metrics_path.read_text())
            metrics["dataset"] = (
                "FracAtlas wrist subset rotated by 180 degrees"
            )

            evaluator.write_json(metrics_path, metrics)

    print("\nAll 18 rotated FracAtlas evaluations completed.")


if __name__ == "__main__":
    main()