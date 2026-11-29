# Load experiment datasets and organize image records by patient.

import csv
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT_DIR = ROOT / "data" / "experiments"

DATASETS = {
    "train_initial",
    "train_noncast",
    "train_all",
    "val_initial",
    "test_initial",
}

REQUIRED_COLUMNS = {"patient_id", "image_path", "label_path", "image_type"}


def load_dataset(name):
    """Load an experiment dataset and resolve its image and label paths."""

    # Ensure the requested dataset name is supported.
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}")

    # Get the path of the requested CSV file in data/experiments/.
    csv_path = EXPERIMENT_DIR / f"{name}.csv"

    # Open the CSV file and read each row as a dictionary,
    # where the keys are the CSV column names.
    with csv_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        # Ensure the CSV contains all four required columns.
        if not REQUIRED_COLUMNS.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing required columns in {csv_path}")

        records = []

        # Store each image as a dictionary in the list records.
        # Convert the relative image and annotation paths from the CSV
        # into absolute paths using the project root directory.
        for row in reader:
            records.append({
                "patient_id": row["patient_id"],
                "image_path": ROOT / row["image_path"],
                "label_path": ROOT / row["label_path"],
                "image_type": row["image_type"],
            })

    return records


def group_by_patient(records):
    """Group dataset image indices by patient for patient-uniform sampling."""

    # Create a dictionary where each new patient ID automatically
    # gets an empty list to store their image indices.
    patients = defaultdict(list)

    # Go through the list records and append each image's index
    # to the list belonging to its patient ID.
    for index, record in enumerate(records):
        patients[record["patient_id"]].append(index)

    # Return a standard dictionary mapping patient IDs to lists
    # of their corresponding image indices.
    return dict(patients)