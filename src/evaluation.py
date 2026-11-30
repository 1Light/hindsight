# Shared evaluation functions for Hindsight validation and testing.

import json
from functools import partial
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO
from ultralytics.data.utils import img2label_paths
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import ops
from ultralytics.utils.metrics import box_iou


ROOT = Path(__file__).resolve().parent.parent
VALIDATION_ROOT = ROOT / "results" / "validation"


IMAGE_SIZE = 1024
BATCH_SIZE = 32


AP_CONFIDENCE = 0.001
NMS_IOU = 0.70
MATCH_IOU = 0.50
MAX_DETECTIONS = 300
MAX_CURVE_POINTS = 1000


def write_json(path, data):
    """Save structured results as readable JSON."""
    # Write data to the JSON file specified by path, using two-space indentation.
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def load_confidence_threshold(experiment, seed, checkpoint):
    """Load the detection confidence threshold selected during validation."""
    # Locate the metrics.json file saved during internal validation for this run.
    run_name = f"{experiment}_seed{seed}"
    path = VALIDATION_ROOT / run_name / "metrics.json"

    # Read the saved validation metrics and settings.
    with path.open(encoding="utf-8") as file:
        summary = json.load(file)

    # Define the validation settings that must match the current evaluation.
    expected = {
        "experiment": experiment,
        "seed": seed,
        "run_name": run_name,
        "split": "val",
        "threshold_selection": "maximize_validation_f1",
        "ap_confidence": AP_CONFIDENCE,
        "nms_iou": NMS_IOU,
        "matching_iou": MATCH_IOU,
        "max_detections": MAX_DETECTIONS,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
    }

    # Reject validation results produced using different evaluation settings.
    for key, value in expected.items():
        if summary.get(key) != value:
            raise ValueError(f"Validation setting mismatch for {run_name}: {key}")

    # Verify that the threshold belongs to the checkpoint being tested.
    if Path(summary["checkpoint"]).resolve() != checkpoint.resolve():
        raise ValueError(f"Validation checkpoint mismatch for {run_name}.")

    # Read the selected threshold and verify that it is within the evaluated range.
    threshold = float(summary["detection_confidence_threshold"])

    if not AP_CONFIDENCE <= threshold <= 1.0:
        raise ValueError(f"Invalid validation confidence threshold for {run_name}.")

    return threshold


def get_images(dataset_config, split):
    """Load and verify the image list for the requested split."""

    # Load the dataset YAML file into the dictionary config.
    with dataset_config.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # Resolve the image list for the requested split (val or test)
    # relative to the directory containing the dataset YAML.
    image_list = (
        dataset_config.parent / config[split]
    ).resolve()

    # Read the image paths from the text file, skip empty lines,
    # and store them as absolute paths in the list images.
    images = [
        (image_list.parent / line.strip()).resolve()
        for line in image_list.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Ensure the image list is not empty.
    if not images:
        raise ValueError(f"The {split} dataset is empty.")

    # Ensure each image appears once to avoid counting it twice during evaluation.
    if len(images) != len(set(images)):
        raise ValueError(f"Duplicate {split} images found.")

    # Convert each image path into its corresponding YOLO annotation path
    # and store these paths in the list labels.
    labels = img2label_paths([str(path) for path in images])

    # Check that every image file and its corresponding annotation file
    # exist on disk, including empty annotation files for negative images.
    for path in [*images, *map(Path, labels)]:
        if not path.is_file():
            raise FileNotFoundError(path)

    return images


def match_detections(iou, num_predictions):
    """Match confidence-ordered predictions to available ground truths."""
    # Initialize a set of matched ground-truth indices and a dictionary matches
    # to store successful prediction-to-ground-truth matches.
    matched_gt = set()
    matches = {}

    # Process predictions in descending confidence order (already sorted by YOLO).
    for pred_index in range(num_predictions):
        # Store unmatched ground-truth indices in the list available.
        # Each row of iou represents a ground-truth box and each column a prediction.
        available = [
            gt_index
            for gt_index in range(iou.shape[0])
            if gt_index not in matched_gt
        ]

        # Stop matching if no unmatched ground-truth boxes remain.
        if not available:
            break

        # Find the available ground-truth box with the highest IoU with this prediction.
        best_index = max(
            available,
            key=lambda index: iou[index, pred_index],
        )
        # Store the IoU of the selected ground-truth box and current prediction.
        best_iou = float(iou[best_index, pred_index])

        # Accept the match only if the IoU is at least 0.5.
        if best_iou >= MATCH_IOU:
            # Mark this ground-truth box as matched so it cannot be matched again.
            matched_gt.add(best_index)
            # Store the prediction index as the dictionary key and the tuple
            # (ground-truth index, IoU) as its value.
            matches[pred_index] = (best_index, best_iou)

    return matches


class HindsightValidator(DetectionValidator):
    """Collect per-image predictions during official YOLO validation."""

    def __init__(self, records, **kwargs):
        # Initialize the standard Ultralytics detection validator with its supplied arguments.
        super().__init__(**kwargs)
        # Keep a reference to the list records so per-image results can be collected.
        self.records = records

    def _process_batch(self, preds, batch):
        # Run the original YOLO matching for this image and store its official
        # true-positive flags at the AP IoU thresholds in statistics.
        statistics = super()._process_batch(preds, batch)

        # Verify that all predicted and annotated boxes belong to class 0 (fracture).
        if (
            (preds["cls"] != 0).any()
            or (batch["cls"] != 0).any()
        ):
            raise ValueError("Unexpected non-fracture class.")

        # Extract predicted and ground-truth bounding boxes for the current image.
        # Each box has four coordinates (x1, y1, x2, y2).
        pred_boxes = preds["bboxes"]
        gt_boxes = batch["bboxes"].reshape(-1, 4)

        # Calculate the IoU between every ground-truth and predicted box
        # in the resized image coordinates. Store the matrix as a NumPy array.
        iou = box_iou(gt_boxes, pred_boxes).cpu().numpy()

        # Match predicted boxes to ground-truth boxes at IoU 0.5 and store the
        # matched indices and IoUs in the dictionary matches.
        matches = match_detections(
            iou,
            len(pred_boxes),
        )

        # Extract the official Boolean true-positive flags at IoU 0.5
        # (the first column of statistics["tp"]).
        expected = statistics["tp"][:, 0]

        # Build a Boolean array indicating whether each prediction was matched
        # by our custom matching function.
        actual = np.array(
            [index in matches for index in range(len(pred_boxes))],
            dtype=bool,
        )

        # Stop evaluation if our true-positive flags differ from the official YOLO flags.
        if not np.array_equal(actual, expected):
            raise RuntimeError(
                "Custom matching disagrees with Ultralytics."
            )

        # Get the original image height and width from the evaluation batch.
        height, width = map(int, batch["ori_shape"])

        # Undo resizing and padding for the predicted boxes using ratio_pad
        # so the saved coordinates can be drawn on the original X-ray.
        pred_boxes = ops.scale_boxes(
            batch["imgsz"],
            pred_boxes.clone(),
            batch["ori_shape"],
            ratio_pad=batch["ratio_pad"],
        ).cpu().tolist()

        # Convert ground-truth boxes back to the original image coordinates as well.
        gt_boxes = ops.scale_boxes(
            batch["imgsz"],
            gt_boxes.clone(),
            batch["ori_shape"],
            ratio_pad=batch["ratio_pad"],
        ).cpu().tolist()

        # Move prediction confidence scores to the CPU and store them in a Python list.
        confidences = preds["conf"].cpu().tolist()

        # Initialize the list predictions to store detailed results for this image.
        predictions = []

        # Pair each predicted box with its confidence score and prediction index.
        for index, (box, confidence) in enumerate(
            zip(pred_boxes, confidences)
        ):
            # Retrieve the matched ground-truth index and IoU, or None for both
            # if the prediction was not matched.
            matched_index, matched_iou = matches.get(
                index,
                (None, None),
            )

            # Add a dictionary containing the box, confidence and matching information
            # for the current prediction to the list predictions.
            predictions.append({
                "confidence": confidence,
                "xyxy": box,
                "matched_gt_index": matched_index,
                "match_iou": matched_iou,
            })

        # Add one dictionary per image to records, containing its absolute path,
        # original dimensions, annotated boxes and predicted boxes.
        self.records.append({
            "image_path": str(Path(batch["im_file"]).resolve()),
            "width": width,
            "height": height,
            "ground_truth": [
                {"xyxy": box} for box in gt_boxes
            ],
            "predictions": predictions,
        })

        # Return the original YOLO statistics so official AP calculation remains unchanged.
        return statistics


def calculate_threshold_metrics(records):
    """Calculate dataset-level metrics at every distinct confidence score."""
    # Combine predictions from all image records into a single list predictions
    # so metrics are calculated across the entire validation or test dataset.
    predictions = [
        prediction
        for record in records
        for prediction in record["predictions"]
    ]

    # Count all annotated fracture boxes across the dataset, including images
    # with more than one fracture.
    num_ground_truth = sum(
        len(record["ground_truth"])
        for record in records
    )

    # Stop if the dataset has no annotated fractures, since recall cannot be evaluated.
    if num_ground_truth == 0:
        raise ValueError("No ground-truth fractures found.")

    # Sort all predictions from highest to lowest confidence for threshold evaluation.
    predictions.sort(
        key=lambda prediction: prediction["confidence"],
        reverse=True,
    )

    # Store the sorted confidence scores in the NumPy array confidences.
    confidences = np.array([
        prediction["confidence"]
        for prediction in predictions
    ])

    # Store a Boolean flag for each prediction in the NumPy array correct.
    # True means it matched a ground-truth box at IoU 0.5.
    correct = np.array([
        prediction["matched_gt_index"] is not None
        for prediction in predictions
    ], dtype=bool)

    # If no predictions were made, return zero precision, recall and F1
    # at the minimum confidence threshold of 0.001.
    if len(predictions) == 0:
        thresholds = np.array([AP_CONFIDENCE])
        precision = np.array([0.0])
        recall = np.array([0.0])
        f1 = np.array([0.0])

    else:
        # Find the last index of each group of identical confidence scores.
        # This ensures predictions with the same confidence enter the counts together.
        indices = np.flatnonzero(
            np.r_[confidences[:-1] != confidences[1:], True]
        )

        # Use the confidence at the end of each group of equal scores as a threshold.
        thresholds = confidences[indices]

        # At each threshold, count accepted matched predictions as TP.
        # The number accepted is indices + 1; subtract TP to get FP.
        # Subtract TP from the total annotated fractures to get FN.
        tp = np.cumsum(correct)[indices]
        fp = indices + 1 - tp
        fn = num_ground_truth - tp

        # Calculate precision, recall and F1 at every candidate threshold.
        precision = tp / (tp + fp)
        recall = tp / num_ground_truth
        f1 = 2 * tp / (2 * tp + fp + fn)

        # Append the minimum AP confidence (0.001) as a candidate.
        # All retained predictions are already included at this threshold,
        # so repeat the final precision, recall and F1 values.
        thresholds = np.r_[thresholds, AP_CONFIDENCE]
        precision = np.r_[precision, precision[-1]]
        recall = np.r_[recall, recall[-1]]
        f1 = np.r_[f1, f1[-1]]

    return thresholds, precision, recall, f1


def build_curves(thresholds, precision, recall, f1, preserve_index=None):
    """Save at most 1,000 curve points, preserving a requested point."""
    # Reduce the number of saved plotting points only when it exceeds 1,000.
    # Threshold selection and metric calculations use the full arrays.
    if len(thresholds) > MAX_CURVE_POINTS:
        # Select 1,000 evenly spaced indices, including the first and last points.
        indices = np.linspace(
            0, len(thresholds) - 1, MAX_CURVE_POINTS, dtype=int
        )

        # If the requested operating point was not selected, replace the nearest
        # interior index with it, keeping both endpoints and the 1,000-point limit.
        if preserve_index is not None and preserve_index not in indices:
            nearest = np.argmin(np.abs(indices[1:-1] - preserve_index)) + 1
            indices[nearest] = preserve_index
            indices.sort()

        # Keep the same selected indices in all four arrays so their values stay aligned.
        thresholds = thresholds[indices]
        precision = precision[indices]
        recall = recall[indices]
        f1 = f1[indices]

    # Build the dictionary curves for curves.json, containing the x and y values
    # and axis labels for all four evaluation plots. Reverse the confidence
    # arrays so confidence increases from left to right.
    curves = {
        "Precision-Recall(B)": {
            "x": recall.tolist(),
            "y": [precision.tolist()],
            "x_label": "Recall",
            "y_label": "Precision",
        },
        "F1-Confidence(B)": {
            "x": thresholds[::-1].tolist(),
            "y": [f1[::-1].tolist()],
            "x_label": "Confidence",
            "y_label": "F1",
        },
        "Precision-Confidence(B)": {
            "x": thresholds[::-1].tolist(),
            "y": [precision[::-1].tolist()],
            "x_label": "Confidence",
            "y_label": "Precision",
        },
        "Recall-Confidence(B)": {
            "x": thresholds[::-1].tolist(),
            "y": [recall[::-1].tolist()],
            "x_label": "Confidence",
            "y_label": "Recall",
        },
    }

    return curves


def build_frozen_threshold_curves(records, threshold):
    """Build test curves without selecting a new confidence threshold."""
    # Build descriptive test curves without selecting a threshold on test data.
    thresholds, precision, recall, f1 = calculate_threshold_metrics(records)

    # Find where the frozen threshold belongs in the descending confidence array.

    index = int(np.searchsorted(-thresholds, -threshold, side="right"))
    # If the threshold is not already present, insert it with the metrics
    # from the preceding confidence score. If no predictions are accepted, use zero.
    if index == 0 or thresholds[index - 1] != threshold:
        thresholds = np.insert(thresholds, index, threshold)
        precision = np.insert(precision, index, precision[index - 1] if index else 0.0)
        recall = np.insert(recall, index, recall[index - 1] if index else 0.0)
        f1 = np.insert(f1, index, f1[index - 1] if index else 0.0)
        preserve_index = index
    else:
        preserve_index = index - 1

    # Save the plotting points while retaining the exact frozen threshold.
    curves = build_curves(
        thresholds, precision, recall, f1, preserve_index=preserve_index
    )

    return curves


def save_predictions(records, output_dir, confidence_threshold):
    """Save predictions and detection-level errors at the selected threshold."""
    # Initialize the dictionary totals to accumulate detection counts across all images.
    totals = {"tp": 0, "fp": 0, "fn": 0}

    # Open predictions.jsonl in results/validation/<run_name>/ or
    # results/test/<run_name>/ for writing one JSON record per image.
    with (output_dir / "predictions.jsonl").open(
        "w", encoding="utf-8"
    ) as file:

        # Process each image record separately.
        for record in records:
            # Reset the detection counts and matched ground-truth indices for this image.
            counts = {"tp": 0, "fp": 0, "fn": 0}
            matched_gt = set()

            for prediction in record["predictions"]:
                # Keep low-confidence predictions in the output for analysis, but exclude
                # them from detection counts and clear their matching information.
                if prediction["confidence"] < confidence_threshold:
                    prediction["match"] = "below_threshold"
                    prediction["matched_gt_index"] = None
                    prediction["match_iou"] = None

                # Count an accepted prediction matched at IoU 0.5 as a true positive
                # and track its matched ground-truth index.
                elif prediction["matched_gt_index"] is not None:
                    prediction["match"] = "TP"

                    matched_gt.add(
                        prediction["matched_gt_index"]
                    )
                    counts["tp"] += 1

                # Count an accepted prediction without a matched ground truth as a false positive.
                else:
                    prediction["match"] = "FP"
                    counts["fp"] += 1

            # Store the indices of annotated fracture boxes with no accepted match
            # in the list unmatched_gt. These are the false negatives.
            unmatched_gt = [
                index
                for index in range(len(record["ground_truth"]))
                if index not in matched_gt
            ]

            counts["fn"] = len(unmatched_gt)

            # Add the missed ground-truth indices and detection counts to this image record
            # for later error analysis in the notebook.
            record["unmatched_gt_indices"] = unmatched_gt
            record["detection_counts"] = counts

            # Add the current image counts to the dataset-wide dictionary totals.
            for key in totals:
                totals[key] += counts[key]

            # Write this image record as one JSON line in predictions.jsonl.
            file.write(json.dumps(record) + "\n")

    return totals


def calculate_metrics(counts):
    """Calculate detection-level precision, recall and F1."""
    # Extract the dataset-wide true-positive, false-positive and false-negative counts.
    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]

    # Calculate detection-level precision, recall and F1 from the counts,
    # returning zero when a denominator is zero.
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn
        else 0.0
    )

    return precision, recall, f1


def evaluate_model(checkpoint, dataset_config, split, images, output_dir):
    """Compute official AP metrics and collect predictions in one pass."""
    # Verify that the requested model checkpoint (normally
    # checkpoints/<run_name>/weights/best.pt) exists before evaluation.
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    # Create the output directory for this run under results/validation/ or results/test/.
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load the trained YOLO model from checkpoint and initialize the list records
    # to collect predictions and ground truths for every evaluated image.
    model = YOLO(str(checkpoint))
    records = []

    # Prepare HindsightValidator with the list records already supplied.
    # YOLO will provide the remaining validator arguments when it starts evaluation.
    validator = partial(
        HindsightValidator,
        records=records,
    )

    # Run inference on the requested val or test split from the dataset YAML.
    # Use confidence 0.001 for AP, NMS IoU 0.7 and at most 300 predictions
    # per image. Collect detailed image records during the same evaluation pass.
    metrics = model.val(
        validator=validator,
        data=str(dataset_config),
        split=split,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=0,
        workers=8,
        conf=AP_CONFIDENCE,
        iou=NMS_IOU,
        max_det=MAX_DETECTIONS,
        plots=False,
        save_json=False,
        save_txt=False,
        project=str(output_dir.parent),
        name=output_dir.name,
        exist_ok=True,
        verbose=True,
    )

    # Extract the absolute paths of the images actually evaluated into the list
    # evaluated_images using the records collected by HindsightValidator.
    evaluated_images = [
        Path(record["image_path"])
        for record in records
    ]

    # Verify that the evaluated image count and set of paths match the requested
    # image list, preventing missing, extra or duplicate images from going unnoticed.
    if (
        len(evaluated_images) != len(images)
        or set(evaluated_images) != set(images)
    ):
        raise RuntimeError(
            "Evaluated images do not match the requested dataset."
        )

    return metrics, records