# Evaluate trained Hindsight models and select confidence thresholds on validation data.

import argparse
import sys
from pathlib import Path

import numpy as np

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
    calculate_threshold_metrics,
    build_curves,
    save_predictions,
    calculate_metrics,
    write_json,
)


EXPERIMENTS = ["A", "B", "C", "D", "E", "F"]
SEEDS = [17, 29, 43]

VALIDATION_DATASET = (
    ROOT / "data" / "experiments" / "yolo" / "train_initial.yaml"
)
OUTPUT_ROOT = ROOT / "results" / "validation"


def select_confidence_threshold(records):
    """Select the confidence threshold that maximizes validation F1."""

    # Calculate precision, recall, and F1 across all distinct prediction
    # confidence scores in the validation dataset. Store the thresholds
    # and their corresponding metrics in four NumPy arrays.
    thresholds, precision, recall, f1 = calculate_threshold_metrics(records)

    # Find the index of the highest F1 score in the array f1.
    # Since thresholds are ordered from highest to lowest, select the
    # last matching index if multiple thresholds achieve the same F1.
    best_index = np.flatnonzero(f1 == f1.max())[-1]
    threshold = float(thresholds[best_index])

    # Build the four evaluation curves with at most 1,000 points each.
    # Ensure the selected confidence threshold is retained when reducing
    # the number of points stored for plotting.
    curves = build_curves(
        thresholds, precision, recall, f1,
        preserve_index=best_index,
    )

    return threshold, curves


def validate_run(experiment, seed, images):
    """Evaluate one checkpoint and save its validation results."""

    # Get the path of best.pt in checkpoints/ and the corresponding
    # output directory in results/validation/ for the experiment and seed.
    run_name = f"{experiment}_seed{seed}"
    checkpoint = ROOT / "checkpoints" / run_name / "weights" / "best.pt"
    output_dir = OUTPUT_ROOT / run_name

    print(f"\n--- VALIDATING {run_name} ---")

    # Evaluate best.pt on the shared validation images using evaluation.py.
    # Store the official YOLO evaluation results in metrics and the
    # per-image predictions and ground-truth boxes in the list records.
    metrics, records = evaluate_model(
        checkpoint, VALIDATION_DATASET, "val", images, output_dir
    )

    # Select the confidence threshold that achieves the highest F1
    # on the validation dataset and generate the evaluation curves.
    detection_confidence_threshold, curves = select_confidence_threshold(records)

    # Save the per-image predictions to predictions.jsonl in the
    # validation output directory and calculate the total TP, FP, and FN
    # counts using the selected confidence threshold.
    counts = save_predictions(
        records, output_dir, detection_confidence_threshold
    )

    # Calculate precision, recall, and F1 from the detection counts
    # stored in the dictionary counts.
    precision, recall, f1 = calculate_metrics(counts)

    # Store the validation metrics, checkpoint path, selected confidence
    # threshold, and evaluation settings in the dictionary summary.
    # The selected threshold will later be loaded by test.py and used
    # without modification when evaluating this checkpoint on test images.
    # mAP50 and mAP50-95 come from the official YOLO evaluation.
    summary = {
        "experiment": experiment,
        "seed": seed,
        "run_name": run_name,
        "checkpoint": str(checkpoint),
        "split": "val",
        "images": len(images),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "detection_confidence_threshold": detection_confidence_threshold,
        "threshold_selection": "maximize_validation_f1",
        "ap_confidence": AP_CONFIDENCE,
        "nms_iou": NMS_IOU,
        "matching_iou": MATCH_IOU,
        "max_detections": MAX_DETECTIONS,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
    }

    # Store the detection-level TP, FP, and FN counts together
    # with the confidence and IoU thresholds used to calculate them.
    confusion = {
        "confidence_threshold": detection_confidence_threshold,
        "matching_iou": MATCH_IOU,
        "detection_level": counts,
    }

    # Save the validation metrics, evaluation curves, and detection counts
    # as separate JSON files in results/validation/<run_name>/.
    write_json(output_dir / "metrics.json", summary)
    write_json(output_dir / "curves.json", curves)
    write_json(output_dir / "confusion.json", confusion)

    # Display the selected confidence threshold and the five
    # validation performance metrics for the current run.
    print(f"\nCompleted {run_name}")
    print(f"Confidence threshold: {detection_confidence_threshold:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")
    print(f"mAP50: {summary['map50']:.4f}")
    print(f"mAP50-95: {summary['map50_95']:.4f}")


def main():

    # Read the experiment identifier (A-F) provided through
    # the required --experiment command-line argument.
    parser = argparse.ArgumentParser(
        description="Evaluate all three seeds of a Hindsight experiment."
    )
    parser.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    args = parser.parse_args()

    # Load and verify the shared validation image paths from val_initial.txt
    # using the val entry in data/experiments/yolo/train_initial.yaml.
    images = get_images(VALIDATION_DATASET, "val")

    print("\n--- HINDSIGHT VALIDATION ---")
    print("Experiment:", args.experiment)
    print("Validation images:", len(images))
    print("Seeds:", SEEDS)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("AP confidence:", AP_CONFIDENCE)
    print("NMS IoU:", NMS_IOU)
    print("Matching IoU:", MATCH_IOU)
    print("Threshold selection: Maximize validation F1")
    print("Output directory:", OUTPUT_ROOT)

    # Evaluate all three seeds of the selected experiment on the
    # same validation images and select a separate confidence
    # threshold for each trained model.
    for seed in SEEDS:
        validate_run(args.experiment, seed, images)

    print(f"\nExperiment {args.experiment}: all seeds validated.")


if __name__ == "__main__":
    main()