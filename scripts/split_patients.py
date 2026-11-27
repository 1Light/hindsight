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
    patients = defaultdict(list)

    with INPUT.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            patients[row["patient_id"]].append(row)

    return patients


def get_stratum(images):
    """Determine the three stratification characteristics of a patient."""
    initial_fracture = any(
        row["image_type"] == "initial"
        and int(row["fracture_count"]) > 0
        for row in images
    )

    has_followup = any(
        row["image_type"] == "followup"
        for row in images
    )

    cast_followup = any(
        row["image_type"] == "followup"
        and row["cast"] == "1"
        for row in images
    )

    return (
        int(initial_fracture),
        int(has_followup),
        int(cast_followup),
    )


def create_split(patients):
    """Create a stratified 70/15/15 patient-level split."""
    patient_ids = sorted(patients)

    strata = {
        patient_id: get_stratum(patients[patient_id])
        for patient_id in patient_ids
    }

    labels = {
        patient_id: "".join(map(str, strata[patient_id]))
        for patient_id in patient_ids
    }

    # Split patients into 70% training and 30% remaining.
    train, remaining = train_test_split(
        patient_ids,
        test_size=2 * round(len(patient_ids) * 0.15),
        random_state=SEED,
        stratify=[labels[p] for p in patient_ids],
    )

    # Divide the remaining patients equally into validation and test.
    val, test = train_test_split(
        remaining,
        test_size=0.5,
        random_state=SEED,
        stratify=[labels[p] for p in remaining],
    )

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

    with OUTPUT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["patient_id", "split"])

        for patient_id in sorted(assignments):
            writer.writerow([patient_id, assignments[patient_id]])


def main():
    print("Reading eligible cohort...")
    patients = load_patients()

    assignments, strata = create_split(patients)

    # Verify that every patient has a split assignment.
    if set(assignments) != set(patients):
        raise ValueError("Patient assignments are incomplete.")

    counts = Counter(assignments.values())
    save_split(assignments)

    print("\nPatient split complete")
    print(f"Total patients: {len(patients):,}")

    for split in SPLITS:
        count = counts[split]
        percentage = count / len(patients) * 100
        print(f"  {split}: {count:,} patients ({percentage:.2f}%)")

    # Report the distribution of each stratification group.
    breakdown = Counter(
        (strata[patient_id], split)
        for patient_id, split in assignments.items()
    )

    print("\nStratification breakdown:")
    print("Initial fracture | Follow-up | Cast follow-up | Train | Val | Test")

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