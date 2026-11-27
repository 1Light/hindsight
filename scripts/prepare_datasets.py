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

    # Create the dictionary datasets, where each dataset name maps
    # to an empty list that will hold its image records.
    datasets = {name: [] for name in DATASETS}

    for row in cohort:

        # Get the patient ID and image type from the cohort record,
        # and retrieve the patient's assigned split from assignments.
        patient_id = row["patient_id"]
        split = assignments[patient_id]
        image_type = row["image_type"]

        # Exclude follow-up images from validation and test because
        # our research evaluates performance on initial images only.
        if split != "train" and image_type == "followup":
            continue

        # Extract the original image path relative to data/raw/
        # to preserve its directory structure.
        relative_path = (ROOT / row["image_path"]).relative_to(RAW_DIR)

        # Construct the corresponding preprocessed image path in
        # data/preprocessed/images/ and label path in data/preprocessed/labels/.
        image_path = PREPROCESSED_DIR / "images" / relative_path
        label_path = (
            PREPROCESSED_DIR / "labels" / relative_path
        ).with_suffix(".txt")

        # Ensure both the preprocessed image and its YOLO annotation
        # file exist before adding the image to an experimental dataset.
        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        if not label_path.is_file():
            raise FileNotFoundError(label_path)

        # Create a dictionary containing the four columns required
        # in the experiment CSV files. Store image and label paths
        # relative to the project root.
        record = {
            "patient_id": patient_id,
            "image_path": image_path.relative_to(ROOT).as_posix(),
            "label_path": label_path.relative_to(ROOT).as_posix(),
            "image_type": image_type,
        }

        if split == "train":

            # Include every eligible training image in train_all,
            # regardless of image type or cast status.
            datasets["train_all"].append(record)

            # Include initial images in both train_initial and
            # train_noncast, regardless of their cast status.
            if image_type == "initial":
                datasets["train_initial"].append(record)
                datasets["train_noncast"].append(record)

            # Include follow-up images in train_noncast only if
            # they do not have the cast tag.
            elif row["cast"] == "0":
                datasets["train_noncast"].append(record)

        # Add initial images from validation and test patients
        # to their respective datasets.
        elif split == "val":
            datasets["val_initial"].append(record)

        elif split == "test":
            datasets["test_initial"].append(record)

    return datasets


def verify_datasets(datasets):
    """Verify dataset inclusion rules and patient-level separation."""

    # Create dictionaries to store the unique image paths and
    # unique patient IDs belonging to each experimental dataset.
    paths = {}
    patients = {}

    for name, records in datasets.items():

        # Ensure every experimental dataset contains at least one image.
        if not records:
            raise ValueError(f"Empty dataset: {name}")

        # Store each dataset's image paths and patient IDs as sets
        # for checking duplicates, inclusion, and patient overlap.
        paths[name] = {row["image_path"] for row in records}
        patients[name] = {row["patient_id"] for row in records}

        # Ensure no image appears more than once within the same dataset.
        # Repeated sampling is handled later by sampler.py.
        if len(paths[name]) != len(records):
            raise ValueError(f"Duplicate images in {name}")

    # Ensure every image in train_initial also appears in train_noncast,
    # and every image in train_noncast also appears in train_all.
    if not (
        paths["train_initial"]
        <= paths["train_noncast"]
        <= paths["train_all"]
    ):
        raise ValueError("Training dataset inclusion rules violated.")

    # Retrieve the patient ID sets for the three splits.
    # Use train_all because it contains both other training datasets.
    train = patients["train_all"]
    val = patients["val_initial"]
    test = patients["test_initial"]

    # Ensure no patient appears in more than one split to prevent
    # patient-level data leakage during validation and testing.
    if train & val or train & test or val & test:
        raise ValueError("Patient overlap between splits.")


def save_datasets(datasets):
    """Save CSV manifests and YOLO image lists."""

    # Create data/experiments/ and data/experiments/yolo/
    # if these directories do not already exist.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    YOLO_DIR.mkdir(parents=True, exist_ok=True)

    for name, records in datasets.items():

        # Save each experimental dataset as a CSV file in data/experiments/,
        # containing patient_id, image_path, label_path, and image_type.
        with (OUTPUT_DIR / f"{name}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(records)

        # Convert the relative image paths from records into absolute
        # paths and store them in the list image_paths.
        image_paths = [
            str((ROOT / row["image_path"]).resolve())
            for row in records
        ]

        # Save the image paths to a text file in data/experiments/yolo/,
        # with one absolute image path per line for YOLO to load.
        (YOLO_DIR / f"{name}.txt").write_text(
            "\n".join(image_paths) + "\n",
            encoding="utf-8",
        )


def save_yolo_configs():
    """Create one YOLO configuration per training dataset."""

    for name in TRAIN_DATASETS:

        # Construct a YAML configuration for the current training dataset.
        # Each configuration points to its own training image list but
        # uses the same validation and test image lists.
        # Define fracture as the only detection class, with class ID 0.
        config = (
            f"path: {ROOT}\n"
            f"train: {YOLO_DIR / (name + '.txt')}\n"
            f"val: {YOLO_DIR / 'val_initial.txt'}\n"
            f"test: {YOLO_DIR / 'test_initial.txt'}\n"
            "nc: 1\n"
            "names:\n"
            "  0: fracture\n"
        )

        # Save the configuration as a YAML file in data/experiments/yolo/.
        (YOLO_DIR / f"{name}.yaml").write_text(
            config, encoding="utf-8"
        )


def main():

    # Load data/processed/cohort.csv into the list cohort and
    # data/processed/patient_splits.csv into the list splits.
    cohort = load_csv(PROCESSED_DIR / "cohort.csv")
    splits = load_csv(PROCESSED_DIR / "patient_splits.csv")

    # Create the dictionary assignments, where each patient ID
    # maps to its assigned split (train, val, or test).
    assignments = {
        row["patient_id"]: row["split"]
        for row in splits
    }

    # Ensure each patient has exactly one split assignment.
    if len(assignments) != len(splits):
        raise ValueError("Duplicate patient assignments.")

    # Ensure every patient in the eligible cohort has a split assignment
    # and that no patient outside the cohort has been assigned a split.
    if set(assignments) != {row["patient_id"] for row in cohort}:
        raise ValueError("Patient assignments do not match the cohort.")

    # Ensure all patients are assigned to one of the three supported splits.
    if not set(assignments.values()) <= {"train", "val", "test"}:
        raise ValueError("Invalid split assignment.")

    # Construct the five experimental datasets and verify their
    # inclusion rules and patient-level separation before saving them.
    datasets = build_datasets(cohort, assignments)
    verify_datasets(datasets)

    # Generate five CSV files, five YOLO image lists,
    # and three YOLO dataset configuration files.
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

    # Calculate and display the number of initial images, follow-up
    # images, total images, and unique patients in each dataset.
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