"""Create a fixed, stratified patient-level split for Hindsight.

Rules: docs/splitting_rules.md
Input: data/processed/cohort.csv
Output: data/processed/patient_splits.csv
"""

import csv
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "cohort.csv"
OUTPUT = ROOT / "data" / "processed" / "patient_splits.csv"

SEED = 42
SPLITS = ("train", "val", "test")


def load_patients():
    """Group eligible images by patient."""

    # Read data/processed/cohort.csv and group its image records
    # by patient ID in the dictionary patients. Each patient ID
    # maps to a list of their eligible image records.
    patients = defaultdict(list)

    with INPUT.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            patients[row["patient_id"]].append(row)

    return patients


def get_stratum(images):
    """Determine the three stratification characteristics of a patient."""

    # Check whether the patient has at least one eligible initial
    # image containing an annotated fracture.
    initial_fracture = any(
        row["image_type"] == "initial"
        and int(row["fracture_count"]) > 0
        for row in images
    )

    # Check whether the patient has at least one eligible follow-up image.
    has_followup = any(
        row["image_type"] == "followup"
        for row in images
    )

    # Check whether the patient has at least one eligible follow-up
    # image with the cast tag.
    cast_followup = any(
        row["image_type"] == "followup"
        and row["cast"] == "1"
        for row in images
    )

    # Convert the three Boolean values into a tuple of binary integers
    # representing the patient's stratification group.
    return (
        int(initial_fracture),
        int(has_followup),
        int(cast_followup),
    )


def create_split(patients):
    """Create a stratified 70/15/15 patient-level split."""

    # Store patient IDs in a sorted list to ensure a consistent
    # starting order when reproducing the split.
    patient_ids = sorted(patients)

    # Create the dictionary strata, where each patient ID maps
    # to a tuple of their three stratification characteristics.
    strata = {
        patient_id: get_stratum(patients[patient_id])
        for patient_id in patient_ids
    }

    # Convert each patient's stratification tuple into a single
    # string label, such as (1, 1, 0) becoming "110".
    # This allows sklearn to stratify using all three characteristics together.
    labels = {
        patient_id: "".join(map(str, strata[patient_id]))
        for patient_id in patient_ids
    }

    # Assign approximately 70% of patients to the list train and
    # 30% to the list remaining, preserving the proportions of
    # the combined stratification groups as closely as possible.
    # Calculate the remaining patient count as twice the desired
    # validation size so validation and test have equal patient counts.
    train, remaining = train_test_split(
        patient_ids,
        test_size=2 * round(len(patient_ids) * 0.15),
        random_state=SEED,
        stratify=[labels[p] for p in patient_ids],
    )

    # Divide the remaining patients equally into the lists val and test,
    # again preserving the proportions of the stratification groups.
    val, test = train_test_split(
        remaining,
        test_size=0.5,
        random_state=SEED,
        stratify=[labels[p] for p in remaining],
    )

    # Create the dictionary assignments, where each patient ID
    # maps to its assigned split (train, val, or test).
    assignments = {
        patient_id: split
        for split, ids in (
            ("train", train),
            ("val", val),
            ("test", test),
        )
        for patient_id in ids
    }

    return assignments, strata


def save_split(assignments):
    """Save one split assignment per patient."""

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    # Save patient assignments to data/processed/patient_splits.csv
    # with two columns: patient_id and split.
    # Sort patient IDs to ensure a consistent output order.
    with OUTPUT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["patient_id", "split"])

        for patient_id in sorted(assignments):
            writer.writerow([patient_id, assignments[patient_id]])


def main():
    print("Reading eligible cohort...")

    # Load eligible image records grouped by patient and create
    # the stratified patient-level split using the fixed seed of 42.
    patients = load_patients()

    assignments, strata = create_split(patients)

    # Ensure every patient in the eligible cohort has a split assignment
    # and that no patient outside the cohort has been assigned a split.
    if set(assignments) != set(patients):
        raise ValueError("Patient assignments are incomplete.")

    # Count the number of patients assigned to each split and
    # save the assignments to data/processed/patient_splits.csv.
    counts = Counter(assignments.values())
    save_split(assignments)

    print("\nPatient split complete")
    print(f"Total patients: {len(patients):,}")

    # Report the patient count and percentage of the total patient
    # population assigned to each split.
    for split in SPLITS:
        count = counts[split]
        percentage = count / len(patients) * 100
        print(f"  {split}: {count:,} patients ({percentage:.2f}%)")

    # Count how many patients from each stratification group
    # are assigned to training, validation, and test.
    breakdown = Counter(
        (strata[patient_id], split)
        for patient_id, split in assignments.items()
    )

    print("\nStratification breakdown:")
    print("Initial fracture | Follow-up | Cast follow-up | Train | Val | Test")

    # Display the distribution of each stratification group across
    # the three splits to verify that the groups are represented proportionally.
    for group in sorted(set(strata.values())):
        print(
            f"{group[0]} | {group[1]} | {group[2]} | "
            f"{breakdown[group, 'train']} | "
            f"{breakdown[group, 'val']} | "
            f"{breakdown[group, 'test']}"
        )

    print(f"\nSaved: {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()