# Patient Splitting Rules

## 1. Data Source

Use `data/processed/cohort.csv`, containing the eligible main-project images. The metal cohort and excluded images are not included.

## 2. Splitting Rules

- **Unit:** Split by `patient_id`, never by individual image. Each patient belongs to exactly one split.
- **Proportions:** 70% training, 15% validation, and 15% testing.
- **Stratification:** Preserve approximately the same proportions of patients with:
  1. At least one initial X-ray containing a fracture bounding box.
  2. At least one eligible follow-up X-ray.
  3. At least one cast-tagged eligible follow-up X-ray.
- **Random seed:** 42, to ensure reproducibility.
- **Consistency:** Use the same patient split for all six experiments (A–F).

## 3. Image Usage

- **Training:** Eligible initial images, plus eligible follow-ups according to each experiment's configuration.
- **Validation:** Eligible initial images only.
- **Testing:** Eligible initial images only.

Follow-up images belonging to patients assigned to validation or testing will not be used in any of the six experiments. This is done to prevent data leakage.

## 4. Output

**Script:** `scripts/split_patients.py`

**Output:** `data/processed/patient_splits.csv`

The output contains one row per eligible patient with two columns:

| Column | Description |
|---|---|
| `patient_id` | Unique patient identifier |
| `split` | `train`, `val`, or `test` |

Patient assignments are generated once and reused across all experiments.