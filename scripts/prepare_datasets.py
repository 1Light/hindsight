# Generate experiment CSV manifests, YOLO image lists, and dataset configurations.

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
PREPROCESSED_DIR = ROOT / "data" / "preprocessed"
OUTPUT_DIR = ROOT / "data" / "experiments"
YOLO_DIR = OUTPUT_DIR / "yolo"

COLUMNS = ["patient_id", "image_path", "label_path", "image_type"]

TRAIN_DATASETS = (
    "train_initial",
    "train_noncast",
    "train_all",
)

DATASETS = TRAIN_DATASETS + ("val_initial", "test_initial")


def load_csv(path):
    """Read a CSV file as a list of dictionaries."""
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def build_datasets(cohort, assignments):
    """Construct the five experimental datasets."""
    datasets = {name: [] for name in DATASETS}

    for row in cohort:
        patient_id = row["patient_id"]
        split = assignments[patient_id]
        image_type = row["image_type"]

        # Validation and test use only initial images.
        if split != "train" and image_type == "followup":
            continue

        relative_path = (ROOT / row["image_path"]).relative_to(RAW_DIR)

        image_path = PREPROCESSED_DIR / "images" / relative_path
        label_path = (
            PREPROCESSED_DIR / "labels" / relative_path
        ).with_suffix(".txt")

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        if not label_path.is_file():
            raise FileNotFoundError(label_path)

        record = {
            "patient_id": patient_id,
            "image_path": image_path.relative_to(ROOT).as_posix(),
            "label_path": label_path.relative_to(ROOT).as_posix(),
            "image_type": image_type,
        }

        if split == "train":
            datasets["train_all"].append(record)

            if image_type == "initial":
                datasets["train_initial"].append(record)
                datasets["train_noncast"].append(record)

            elif row["cast"] == "0":
                datasets["train_noncast"].append(record)

        elif split == "val":
            datasets["val_initial"].append(record)

        elif split == "test":
            datasets["test_initial"].append(record)

    return datasets


def verify_datasets(datasets):
    """Verify dataset inclusion rules and patient-level separation."""
    paths = {}
    patients = {}

    for name, records in datasets.items():
        if not records:
            raise ValueError(f"Empty dataset: {name}")

        paths[name] = {row["image_path"] for row in records}
        patients[name] = {row["patient_id"] for row in records}

        if len(paths[name]) != len(records):
            raise ValueError(f"Duplicate images in {name}")

    if not (
        paths["train_initial"]
        <= paths["train_noncast"]
        <= paths["train_all"]
    ):
        raise ValueError("Training dataset inclusion rules violated.")

    train = patients["train_all"]
    val = patients["val_initial"]
    test = patients["test_initial"]

    if train & val or train & test or val & test:
        raise ValueError("Patient overlap between splits.")


def save_datasets(datasets):
    """Save CSV manifests and YOLO image lists."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    YOLO_DIR.mkdir(parents=True, exist_ok=True)

    for name, records in datasets.items():
        # Save CSV manifest.
        with (OUTPUT_DIR / f"{name}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(records)

        # Save YOLO image list using absolute image paths.
        image_paths = [
            str((ROOT / row["image_path"]).resolve())
            for row in records
        ]

        (YOLO_DIR / f"{name}.txt").write_text(
            "\n".join(image_paths) + "\n",
            encoding="utf-8",
        )


def save_yolo_configs():
    """Create one YOLO configuration per training dataset."""
    for name in TRAIN_DATASETS:
        config = (
            f"path: {ROOT}\n"
            f"train: {YOLO_DIR / (name + '.txt')}\n"
            f"val: {YOLO_DIR / 'val_initial.txt'}\n"
            f"test: {YOLO_DIR / 'test_initial.txt'}\n"
            "nc: 1\n"
            "names:\n"
            "  0: fracture\n"
        )

        (YOLO_DIR / f"{name}.yaml").write_text(
            config, encoding="utf-8"
        )


def main():
    cohort = load_csv(PROCESSED_DIR / "cohort.csv")
    splits = load_csv(PROCESSED_DIR / "patient_splits.csv")

    assignments = {
        row["patient_id"]: row["split"]
        for row in splits
    }

    if len(assignments) != len(splits):
        raise ValueError("Duplicate patient assignments.")

    if set(assignments) != {row["patient_id"] for row in cohort}:
        raise ValueError("Patient assignments do not match the cohort.")

    if not set(assignments.values()) <= {"train", "val", "test"}:
        raise ValueError("Invalid split assignment.")

    datasets = build_datasets(cohort, assignments)
    verify_datasets(datasets)

    save_datasets(datasets)
    save_yolo_configs()

    print("Experiment dataset preparation complete\n")

    print(
        f"{'Dataset':<20}"
        f"{'Initial':>10}"
        f"{'Follow-up':>12}"
        f"{'Total':>10}"
        f"{'Patients':>10}"
    )
    print("-" * 62)

    for name, records in datasets.items():
        initial = sum(
            row["image_type"] == "initial"
            for row in records
        )
        followup = len(records) - initial
        patients = len({row["patient_id"] for row in records})

        print(
            f"{name:<20}"
            f"{initial:>10,}"
            f"{followup:>12,}"
            f"{len(records):>10,}"
            f"{patients:>10,}"
        )

    print("\nPatient-level separation: PASSED")
    print("Training dataset inclusion: PASSED")
    print("Files generated: 13")
    print(f"Output: {OUTPUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()