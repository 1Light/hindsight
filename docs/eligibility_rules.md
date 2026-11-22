# Dataset Eligibility Rules

## 1. Purpose

This document defines how the GRAZPEDWRI-DX dataset is divided into three mutually exclusive groups:

- **Main cohort:** Eligible initial and follow-up X-rays used in the main research experiments.
- **Metal cohort:** All X-rays belonging to patients with at least one metal bounding-box annotation.
- **Excluded:** Remaining X-rays that do not meet the main-cohort eligibility rules.

Every original image must belong to exactly one group. The original images, annotations, and metadata remain unchanged.

## 2. Data Sources

The classification uses:

- `data/raw/dataset.csv`: Patient identifiers, study numbers, image identifiers, and additional metadata.
- `data/raw/folder_structure/supervisely/wrist/ann/`: Original JSON annotations containing image-level tags and annotated objects.
- `data/raw/images_part1/` through `images_part4/`: Original X-ray images.

The Supervisely JSON files are the source for image tags and bounding-box annotations.

The `study_number` field identifies the examination sequence within a patient. A higher study number indicates a later recorded examination.

## 3. Metal Cohort

### M1: Metal-associated patient exclusion

If any image belonging to a patient contains at least one object with `classTitle = "metal"`, all images belonging to that patient are assigned to the metal cohort.

- Evaluate M1 before main-cohort eligibility.
- Reserve the entire patient, preventing overlap with the main cohort.
- Cast tags and `foreignbody` objects do not trigger M1.
- Metal-containing images are not considered invalid. Their exclusion defines the main study population and preserves a separate cohort for future analysis.

**Output:** `data/processed/metal_cohort.csv`

## 4. Main Cohort: Eligible Initial X-Rays

Only patients not assigned to the metal cohort are considered.

An image qualifies as an initial X-ray if it satisfies all three rules.

| Rule | Requirement |
|---|---|
| I1 | The image has its own `initial_exam` tag. |
| I2 | The image does not have a `diagnosis_uncertain` tag. |
| I3 | Its image, metadata, and annotation records are valid. |

An image satisfying I1–I3 is classified as `initial`.

Cast-tagged initial images are allowed.

An initial-tagged image that fails I2 or I3 is excluded rather than reclassified as a follow-up.

## 5. Main Cohort: Eligible Follow-Up X-Rays

An image qualifies as a follow-up if it satisfies all six rules.

| Rule | Requirement |
|---|---|
| F1 | The image does not have an `initial_exam` tag. |
| F2 | The image does not have a `diagnosis_uncertain` tag. |
| F3 | Its patient has at least one eligible initial X-ray satisfying I1–I3. |
| F4 | Its `study_number` is greater than the patient's earliest eligible initial-study number. |
| F5 | No image belonging to the same patient and study has an `initial_exam` tag. |
| F6 | Its image, metadata, and annotation records are valid. |

An image satisfying F1–F6 is classified as `followup`.

Both cast-tagged and non-cast-tagged follow-ups are allowed.

### Interpretation of Follow-Ups

An eligible follow-up is an image from a later recorded examination of a patient who has an eligible initial image.

The metadata does not establish that the later examination concerns the same injury. Therefore, these images are identified using examination order, not clinically verified as follow-ups of the same fracture.

### Mixed-Status Studies

A study may contain multiple X-rays, potentially including images of different wrists.

If one image has an `initial_exam` tag and another image in the same patient-study does not, the untagged image is not automatically considered either initial or follow-up.

- The untagged image fails F5 and is excluded unless it has already failed an earlier follow-up rule.
- The initial-tagged image remains eligible if it satisfies I1–I3.

## 6. Record Validity

Rules I3 and F6 require that:

- The image has a unique metadata record with the required identifiers.
- The patient ID and study number are present and valid.
- The original PNG exists and can be decoded.
- The corresponding Supervisely JSON exists and can be parsed.
- Image dimensions agree with the annotation dimensions.
- Fracture annotations have valid bounding-box coordinates, positive dimensions, and lie within the image boundaries.

Images failing these checks must not be silently accepted or repaired. Any record-validity failures must be reported for investigation.

## 7. Classification and Exclusion Order

First, apply M1 to reserve all images belonging to metal-associated patients.

For the remaining images, use the presence of `initial_exam` to determine whether to evaluate initial rules (I1–I3) or follow-up rules (F1–F6).

Evaluate the applicable rules in their listed order. If all pass, the image enters `cohort.csv`. Otherwise, it enters `excluded.csv`, with the **first failed rule** recorded in `failed_rule`.

## 8. Required Outputs

The cohort-building script is `scripts/build_cohort.py`.

It produces three CSV files under `data/processed/`.

### 8.1 `cohort.csv`

Contains every eligible main-project image.

| Column | Description |
|---|---|
| `filestem` | Unique image identifier |
| `patient_id` | Patient identifier |
| `study_number` | Examination sequence number |
| `image_type` | `initial` or `followup` |
| `cast` | Cast-tag indicator (0 or 1) |
| `fracture_count` | Number of fracture bounding boxes |
| `image_path` | Project-relative path to the original PNG |
| `annotation_path` | Project-relative path to the original JSON |

### 8.2 `metal_cohort.csv`

Contains all images belonging to patients satisfying M1.

| Column | Description |
|---|---|
| `filestem` | Unique image identifier |
| `patient_id` | Patient identifier |
| `study_number` | Examination sequence number |
| `metal` | Whether the image contains a metal bounding box (0 or 1) |
| `cast` | Cast-tag indicator (0 or 1) |
| `fracture_count` | Number of fracture bounding boxes |
| `image_path` | Project-relative path to the original PNG |
| `annotation_path` | Project-relative path to the original JSON |

### 8.3 `excluded.csv`

Contains non-metal-cohort images that fail main eligibility.

| Column | Description |
|---|---|
| `filestem` | Unique image identifier |
| `patient_id` | Patient identifier |
| `study_number` | Examination sequence number |
| `failed_rule` | First failed eligibility rule ID |
| `cast` | Cast-tag indicator (0 or 1) |
| `fracture_count` | Number of fracture bounding boxes |
| `image_path` | Project-relative path to the original PNG |
| `annotation_path` | Project-relative path to the original JSON |

All three outputs use consistent, deterministic row ordering and project-relative paths.

## 9. Scope and Limitations

These eligibility rules define the research population. They do not determine whether a patient clinically has a fracture.

An image may contain an AO fracture classification without an annotated fracture bounding box. Such images are not excluded solely for lacking fracture boxes.
    - Reason: The dataset authors explain that a patient may have a confirmed fracture, but the fracture isn't clearly visible in every X-ray view.

Cast tags do not affect main-cohort eligibility.

Patients with metal annotations are excluded by study design, not because their X-rays are defective or unsuitable for fracture detection.

No train/validation/test assignments, pixel preprocessing, or YOLO-label conversion occur during cohort construction.

The original dataset remains unchanged.