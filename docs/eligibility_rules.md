# Dataset Eligibility Rules

## 1. Purpose

This document defines how the GRAZPEDWRI-DX dataset is divided into two mutually exclusive groups:

- **Eligible cohort:** Eligible initial and follow-up X-rays used in the research experiments.
- **Excluded:** X-rays that do not meet the eligibility rules.

Every original image must belong to exactly one group upon successful cohort construction. The original images, annotations, and metadata remain unchanged.

## 2. Data Sources

The classification uses:

- `data/raw/dataset.csv`: Patient identifiers, study numbers, image identifiers, and additional metadata.
- `data/raw/folder_structure/supervisely/wrist/ann/`: Original JSON annotations containing image-level tags and annotated objects.
- `data/raw/images_part1/` through `images_part4/`: Original X-ray images.

The Supervisely JSON files are the source for image tags and bounding-box annotations.

The `study_number` field identifies the examination sequence within a patient. A higher study number indicates a later recorded examination.

## 3. Eligible Initial X-Rays

An image qualifies as an initial X-ray if it satisfies all three rules.

| Rule | Requirement |
|---|---|
| I1 | The image has its own `initial_exam` tag. |
| I2 | The image does not have a `diagnosis_uncertain` tag. |
| I3 | Its image, metadata, and annotation records are valid. |

An image satisfying I1–I3 is classified as `initial`.

An initial-tagged image that fails I2 or I3 is excluded rather than reclassified as a follow-up.

## 4. Eligible Follow-Up X-Rays

An image qualifies as a follow-up if it satisfies all six rules.

| Rule | Requirement |
|---|---|
| F1 | The image does not have an `initial_exam` tag. |
| F2 | The image does not have a `diagnosis_uncertain` tag. |
| F3 | Its patient has at least one eligible initial X-ray satisfying I1–I3. |
| F4 | Its `study_number` is greater than the patient's earliest eligible initial-study number. |
| F5 | If multiple images belong to the same patient and study, none of them have an `initial_exam` tag. |
| F6 | Its image, metadata, and annotation records are valid. |

An image satisfying F1–F6 is classified as `followup`.

### Interpretation of Follow-Ups

An eligible follow-up is an image from a later recorded examination of a patient who has an eligible initial image.

The metadata does not establish that the later examination concerns the same injury. Therefore, these images are identified using examination order, not clinically verified as follow-ups of the same fracture.

### Clarification of Rule F5

A study may contain multiple X-rays, potentially including images of different wrists.

If one image has an `initial_exam` tag and another image in the same patient-study does not, the untagged image is not automatically considered either initial or follow-up.

- The untagged image does not satisfy F5 and is excluded.
- The initial-tagged image remains eligible if it satisfies I1–I3.

## 5. Record Validity

Rules I3 and F6 require that:

- The image has a unique metadata record with the required identifiers.
- The patient ID and study number are present and valid.
- The original PNG exists and can be decoded.
- The corresponding Supervisely JSON exists and can be parsed.
- Image dimensions agree with the annotation dimensions.
- Fracture annotations have valid bounding-box coordinates, positive dimensions, and lie within the image boundaries.

Images failing these checks must not be silently accepted or repaired.

Dataset-level integrity errors that prevent reliable classification must stop cohort construction and be reported for investigation. Individual image-validity failures are recorded through the applicable eligibility rule.

## 6. Classification and Exclusion Order

The eligibility rules are evaluated in their listed order. If all applicable rules pass, the image enters `cohort.csv`. Otherwise, it enters `excluded.csv`, with the first failed rule recorded in `failed_rule`.

## 7. Required Outputs

The cohort-building script is `scripts/build_cohort.py`.

It produces two CSV files under `data/processed/`.

### 7.1 `cohort.csv`

Contains every eligible initial and follow-up image.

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

### 7.2 `excluded.csv`

Contains all images that fail the eligibility rules.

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

Both outputs use consistent, deterministic row ordering and project-relative paths.

## 8. Scope and Limitations

These eligibility rules define the research population. They do not determine whether a patient clinically has a fracture.

The project performs single-class object detection. Fracture is the only target class. All other object classes are ignored during YOLO-label conversion and do not affect image eligibility.

Images without annotated fracture bounding boxes remain eligible and serve as negative examples for fracture localization.

An image may contain an AO fracture classification without an annotated fracture bounding box. Such images are not excluded solely for lacking fracture boxes because a confirmed fracture may not be clearly visible in every X-ray view.

No train/validation/test assignments, sampling, pixel preprocessing, or YOLO-label conversion occur during cohort construction.

The original dataset remains unchanged.