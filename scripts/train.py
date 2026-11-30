# Run YOLOv8s experiments, automatically resuming or skipping completed seeds.

import argparse
import csv
import sys
from functools import partial
from pathlib import Path

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trainer import HindsightTrainer


EXPERIMENTS = {
    "A": ("train_initial", "image_uniform"),
    "B": ("train_initial", "patient_uniform"),
    "C": ("train_noncast", "image_uniform"),
    "D": ("train_noncast", "patient_uniform"),
    "E": ("train_all", "image_uniform"),
    "F": ("train_all", "patient_uniform"),
}

SEEDS = [17, 29, 43]
NUM_SAMPLES = 8000
EPOCHS = 50
BATCH_SIZE = 32
IMAGE_SIZE = 1024


def completed_epochs(run_dir):
    """Read the last completed epoch from the training results."""

    # Locate results.csv in the checkpoint directory for the current run.
    # If the file does not exist, return zero completed epochs.
    results = run_dir / "results.csv"

    if not results.is_file():
        return 0

    # Load the per-epoch training results into the list rows,
    # where each dictionary contains the metrics for one epoch.
    with results.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file, skipinitialspace=True))

    # Return the epoch number from the last row, or zero
    # if the CSV does not contain any training results.
    return int(float(rows[-1]["epoch"])) if rows else 0


def main():

    # Read the experiment identifier (A-F) provided through
    # the required --experiment command-line argument.
    parser = argparse.ArgumentParser(
        description="Run a Hindsight experiment for all three seeds."
    )
    parser.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    args = parser.parse_args()

    # Retrieve the training dataset name and sampling strategy
    # for the selected experiment from the dictionary EXPERIMENTS.
    dataset_name, sampling_strategy = EXPERIMENTS[args.experiment]

    # Locate the corresponding dataset YAML file in data/experiments/yolo/
    # and the pretrained YOLOv8s weights in models/pretrained/.
    dataset_config = (
        ROOT / "data" / "experiments" / "yolo" / f"{dataset_name}.yaml"
    )
    weights = ROOT / "models" / "pretrained" / "yolov8s.pt"

    # Ensure both files exist before starting training.
    if not dataset_config.is_file():
        raise FileNotFoundError(dataset_config)

    if not weights.is_file():
        raise FileNotFoundError(weights)

    # Define the training configuration shared across all six experiments.
    # Only the training dataset and sampling strategy differ between experiments.
    settings = {
        "data": str(dataset_config),
        "epochs": EPOCHS,
        "batch": BATCH_SIZE,
        "imgsz": IMAGE_SIZE,
        "device": "0",
        "workers": 8,
        "deterministic": True,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        "cos_lr": False,
        "warmup_epochs": 3.0,
        "momentum": 0.9,
        "weight_decay": 0.0005,
        "box": 7.5,
        "cls": 0.5,
        "dfl": 1.5,
        "nbs": BATCH_SIZE,
        "amp": True,
        "patience": 0,
        "val": True,
        "iou": 0.7, # NMS IoU threshold during validation.
        "save": True,
        "save_period": -1,
        "plots": False,
        "compile": False,
        "project": str(ROOT / "checkpoints"),
        "exist_ok": False,

        # Approved conservative X-ray augmentations.
        "fliplr": 0.5,
        "degrees": 5.0,
        "translate": 0.05,
        "scale": 0.1,
        "hsv_v": 0.1,

        # Disable unwanted augmentations.
        "mosaic": 0.0,
        "close_mosaic": 0,
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "flipud": 0.0,
        "shear": 0.0,
        "perspective": 0.0,
        "mixup": 0.0,
        "cutmix": 0.0,
        "copy_paste": 0.0,
        "bgr": 0.0,
    }

    # Display the experiment configuration and total number
    # of image exposures per seed, including repeated samples.
    print("\n--- HINDSIGHT EXPERIMENT ---")
    print("Experiment:", args.experiment)
    print("Dataset:", dataset_name)
    print("Sampling:", sampling_strategy)
    print("Seeds:", SEEDS)
    print("Samples per epoch:", NUM_SAMPLES)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Image size:", IMAGE_SIZE)
    print("Image exposures per run:", NUM_SAMPLES * EPOCHS)

    # Train the three seeds of the selected experiment sequentially.
    for seed in SEEDS:

        # Construct the checkpoint directory and the paths of last.pt
        # and best.pt for the current experiment and seed.
        run_name = f"{args.experiment}_seed{seed}"
        run_dir = ROOT / "checkpoints" / run_name

        last = run_dir / "weights" / "last.pt"
        best = run_dir / "weights" / "best.pt"

        # Determine whether a previous training checkpoint exists.
        resume = last.is_file()

        if resume:

            # Load last.pt onto the CPU to inspect its saved epoch
            # and optimizer state without occupying GPU memory.
            checkpoint = torch.load(
                last,
                map_location="cpu",
                weights_only=False,
            )

            # Convert YOLO's zero-based checkpoint epoch into
            # the number of completed training epochs.
            saved_epoch = checkpoint["epoch"] + 1

            # Skip the run if results.csv confirms that the required epochs
            # are completed, best.pt exists, and last.pt indicates completed
            # training or has had its optimizer state removed.
            if (
                completed_epochs(run_dir) >= EPOCHS
                and best.is_file()
                and (
                    saved_epoch >= EPOCHS
                    or checkpoint.get("optimizer") is None
                )
            ):
                print(f"\nSkipping {run_name}: already completed.")
                del checkpoint
                continue

            # An unfinished run must contain a saved optimizer state
            # to resume training using YOLO's standard resume mechanism.
            if checkpoint.get("optimizer") is None:
                raise ValueError(
                    f"{run_name}: checkpoint is not resumable."
                )

            print(
                f"\nResuming {run_name}: "
                f"{saved_epoch}/{EPOCHS} epochs completed."
            )

            del checkpoint

        # Prevent starting a new run in an existing checkpoint directory
        # that does not contain a checkpoint from which we can resume.
        elif run_dir.exists():
            raise FileExistsError(
                f"{run_name}: directory exists without last.pt. "
                "Inspect it before restarting."
            )

        else:
            print(f"\nStarting {run_name} from pretrained YOLOv8s.")

        # Configure HindsightTrainer from src/trainer.py with the selected
        # dataset, sampling strategy, seed, and number of samples per epoch.
        # Use partial to provide these arguments when YOLO creates the trainer.
        configured_trainer = partial(
            HindsightTrainer,
            dataset_name=dataset_name,
            sampling_strategy=sampling_strategy,
            sampling_seed=seed,
            num_samples=NUM_SAMPLES,
        )

        # Load the model from last.pt when resuming an interrupted run.
        # Otherwise, initialize it using the original pretrained YOLOv8s weights.
        model = YOLO(str(last if resume else weights))

        # For interrupted runs, restore the saved training configuration,
        # model weights, optimizer state, and training progress.
        if resume:
            model.train(
                trainer=configured_trainer,
                resume=True,
            )

        # For new runs, train using the shared configuration,
        # the current seed, and the custom sampling strategy.
        else:
            model.train(
                trainer=configured_trainer,
                seed=seed,
                name=run_name,
                **settings,
            )

        # Confirm that results.csv contains the required number of completed
        # epochs and best.pt exists before moving to the next seed.
        if completed_epochs(run_dir) != EPOCHS or not best.is_file():
            raise RuntimeError(f"{run_name}: training is incomplete.")

        print(f"Completed {run_name}: {EPOCHS} epochs.")

    print(f"\nExperiment {args.experiment}: all seeds completed.")


if __name__ == "__main__":
    main()