# Evaluate trained Hindsight models on FracAtlas using frozen validation thresholds.

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluation import (
    IMAGE_SIZE,
    BATCH_SIZE,
    AP_CONFIDENCE,
    NMS_IOU,
    MATCH_IOU,
    MAX_DETECTIONS,
    get_images,
    evaluate_model,
    load_confidence_threshold,
    build_frozen_threshold_curves,
    save_predictions,
    calculate_metrics,
    write_json,
)

from test import EXPERIMENTS, SEEDS

FRACATLAS_DATASET = ROOT / "data" / "external" / "fractatlas_wrist" / "data.yaml"
OUTPUT_ROOT = ROOT / "results" / "fracatlas"


def test_run(experiment, seed, images):
    """Evaluate one checkpoint on FracAtlas without changing its threshold."""
    # Locate best.pt in checkpoints/ and the output directory in
    # results/fracatlas/ for this experiment and seed.
    run_name = f"{experiment}_seed{seed}"
    checkpoint = ROOT / "checkpoints" / run_name / "weights" / "best.pt"
    output_dir = OUTPUT_ROOT / run_name

    # Load the confidence threshold selected during internal validation
    # for this specific experiment and seed.
    threshold = load_confidence_threshold(experiment, seed, checkpoint)

    # Prevent existing external test results from being accidentally overwritten.
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite FracAtlas results: {output_dir}")

    print(f"\n--- FRACATLAS TESTING {run_name} ---")
    print(f"Frozen validation confidence threshold: {threshold:.4f}")

    # Evaluate best.pt on the selected FracAtlas wrist images. Store the official YOLO
    # metrics in metrics and the per-image predictions and annotations in records.
    metrics, records = evaluate_model(
        checkpoint, FRACATLAS_DATASET, "test", images, output_dir
    )

    # Build the four test evaluation curves while retaining the frozen
    # validation threshold. These curves are for analysis, not threshold selection.
    curves = build_frozen_threshold_curves(records, threshold)

    # Save per-image predictions to predictions.jsonl and count true positives,
    # false positives, and false negatives at the frozen validation threshold.
    counts = save_predictions(records, output_dir, threshold)

    # Calculate the final test precision, recall, and F1 from the detection counts.
    precision, recall, f1 = calculate_metrics(counts)

    # Store the final test metrics, checkpoint path, frozen threshold, and settings.
    # Precision, recall, and F1 use the frozen threshold; mAP comes from YOLO.
    summary = {
        "experiment": experiment,
        "seed": seed,
        "run_name": run_name,
        "checkpoint": str(checkpoint),
        "dataset": "FracAtlas wrist subset",
        "split": "test",
        "images": len(images),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "detection_confidence_threshold": threshold,
        "threshold_selection": "frozen_from_validation",
        "ap_confidence": AP_CONFIDENCE,
        "nms_iou": NMS_IOU,
        "matching_iou": MATCH_IOU,
        "max_detections": MAX_DETECTIONS,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
    }

    # Store the detection counts and the confidence and IoU thresholds used.
    confusion = {
        "confidence_threshold": threshold,
        "matching_iou": MATCH_IOU,
        "detection_level": counts,
    }

    # Save metrics, curves, and detection counts in results/fracatlas/<run_name>/.
    write_json(output_dir / "metrics.json", summary)
    write_json(output_dir / "curves.json", curves)
    write_json(output_dir / "confusion.json", confusion)

    # Display the five final test performance metrics for this run.
    print(f"\nCompleted {run_name}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")
    print(f"mAP50: {summary['map50']:.4f}")
    print(f"mAP50-95: {summary['map50_95']:.4f}")


def main():
    # Read the experiment identifier (A-F) from the required command-line argument.
    parser = argparse.ArgumentParser(
        description="Evaluate Hindsight on the FracAtlas wrist dataset."
    )
    parser.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    args = parser.parse_args()

    # Load the prepared FracAtlas image paths from test.txt using data.yaml
    # and verify that the list contains the expected 783 images.
    images = get_images(FRACATLAS_DATASET, "test")

    if len(images) != 783:
        raise ValueError(f"Expected 783 FracAtlas images, found {len(images)}")

    print("\n--- HINDSIGHT FRACATLAS EXTERNAL TESTING ---")
    print("Experiment:", args.experiment)
    print("Test images:", len(images))
    print("Seeds:", SEEDS)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("AP confidence:", AP_CONFIDENCE)
    print("NMS IoU:", NMS_IOU)
    print("Matching IoU:", MATCH_IOU)
    print("Threshold selection: Frozen from internal validation")
    print("Output directory:", OUTPUT_ROOT)

    # Evaluate all three seeds on the same test images using each seed's
    # own frozen validation threshold.
    for seed in SEEDS:
        test_run(args.experiment, seed, images)

    print(f"\nExperiment {args.experiment}: FracAtlas testing completed.")


if __name__ == "__main__":
    main()