
"""Create a fixed, stratified patient-level split for Hindsight.

Rules: docs/splitting_rules.md
Input: data/processed/cohort.csv
Output: data/processed/patient_splits.csv
"""

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "cohort.csv"
OUTPUT = ROOT / "data" / "processed" / "patient_splits.csv"

SEED = 42
PROPORTIONS = (0.70, 0.15, 0.15)
SPLITS = ("train", "val", "test")


def load_patient_groups():
    """Group images by patient and calculate stratification characteristics."""
    patients = defaultdict(list)

    with INPUT.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            patients[row["patient_id"]].append(row)

    if not patients:
        raise ValueError("The input cohort is empty.")

    groups = defaultdict(list)

    for patient_id, images in patients.items():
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

        if cast_followup and not has_followup:
            raise ValueError(
                f"Patient {patient_id} has inconsistent follow-up metadata."
            )

        group = (initial_fracture, has_followup, cast_followup)
        groups[group].append(patient_id)

    return patients, groups


def allocate_counts(group_sizes):
    """Allocate patients proportionally, preserving exact overall split sizes.

    Uses largest-remainder allocation for every group, then adjusts
    rounding differences to reach the overall target split sizes.
    """
    total = sum(group_sizes.values())

    # Train receives the remainder after assigning the two 15% shares.
    n_val = round(total * PROPORTIONS[1])
    n_test = round(total * PROPORTIONS[2])

    targets = {
        "train": total - n_val - n_test,
        "val": n_val,
        "test": n_test,
    }

    allocations = {}
    remainders = {}

    for group, size in group_sizes.items():
        exact = {
            split: size * proportion
            for split, proportion in zip(SPLITS, PROPORTIONS)
        }

        counts = {
            split: int(exact[split])
            for split in SPLITS
        }

        fractions = {
            split: exact[split] - counts[split]
            for split in SPLITS
        }

        remaining = size - sum(counts.values())

        for split in sorted(
            SPLITS,
            key=lambda s: (-fractions[s], SPLITS.index(s)),
        )[:remaining]:
            counts[split] += 1

        allocations[group] = counts
        remainders[group] = fractions

    # Correct any small global rounding differences without changing
    # the total patient count of an individual stratum.
    while True:
        current = {
            split: sum(a[split] for a in allocations.values())
            for split in SPLITS
        }

        deficits = {
            split: targets[split] - current[split]
            for split in SPLITS
        }

        receivers = [s for s in SPLITS if deficits[s] > 0]
        donors = [s for s in SPLITS if deficits[s] < 0]

        if not receivers and not donors:
            break

        receiver = receivers[0]
        donor = donors[0]

        candidates = [
            group
            for group in allocations
            if allocations[group][donor] > 0
        ]

        if not candidates:
            raise ValueError("Unable to satisfy global split targets.")

        # Prefer moving a patient where rounding least favors the donor
        # and most favors the receiving split.
        group = max(
            candidates,
            key=lambda g: (
                remainders[g][receiver] - remainders[g][donor],
                group_sizes[g],
            ),
        )

        allocations[group][donor] -= 1
        allocations[group][receiver] += 1

    return allocations, targets


def create_split(groups, allocations):
    """Shuffle within each stratum and assign patients using seed 42."""
    rng = random.Random(SEED)
    assignments = {}

    for group in sorted(groups):
        patient_ids = sorted(groups[group])
        rng.shuffle(patient_ids)

        counts = allocations[group]

        n_train = counts["train"]
        n_val = counts["val"]

        for patient_id in patient_ids[:n_train]:
            assignments[patient_id] = "train"

        for patient_id in patient_ids[n_train:n_train + n_val]:
            assignments[patient_id] = "val"

        for patient_id in patient_ids[n_train + n_val:]:
            assignments[patient_id] = "test"

    return assignments


def verify_split(patients, assignments, targets):
    """Check coverage, exact split sizes, and patient-level uniqueness."""
    if set(patients) != set(assignments):
        raise ValueError("Some patients are missing or unexpectedly assigned.")

    counts = Counter(assignments.values())

    for split, expected in targets.items():
        if counts[split] != expected:
            raise ValueError(
                f"Incorrect {split} size: {counts[split]} != {expected}"
            )

    if set(counts) != set(SPLITS):
        raise ValueError("Unexpected or missing split labels.")

    return counts


def save_split(assignments):
    """Write one deterministic assignment per patient."""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["patient_id", "split"])

        for patient_id in sorted(assignments):
            writer.writerow([patient_id, assignments[patient_id]])


def main():
    print("Reading eligible cohort...")
    patients, groups = load_patient_groups()

    print(f"Patients: {len(patients):,}")
    print(f"Stratification groups: {len(groups)}")

    allocations, targets = allocate_counts({
        group: len(ids)
        for group, ids in groups.items()
    })

    assignments = create_split(groups, allocations)
    counts = verify_split(patients, assignments, targets)

    save_split(assignments)

    print("\nPatient split complete:")
    for split in SPLITS:
        count = counts[split]
        print(f"  {split}: {count:,} patients "
              f"({count / len(patients) * 100:.2f}%)")

    print("\nStratification breakdown:")
    print("Initial fracture | Follow-up | Cast follow-up | "
          "Train | Val | Test")

    for group in sorted(groups):
        a = allocations[group]
        print(
            f"{int(group[0])} | {int(group[1])} | {int(group[2])} | "
            f"{a['train']} | {a['val']} | {a['test']}"
        )

    print(f"\nSaved: {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()