# Hindsight: Pediatric Wrist Fracture Detection

Hindsight investigates whether incorporating follow-up X-rays and using
patient-uniform sampling can improve pediatric wrist fracture detection
on initial examination images.

The project uses YOLOv8s to conduct six controlled experiments, each
repeated across three training seeds. In addition to evaluating detection
performance, we investigate subgroup performance, detection errors,
external generalization, sensitivity to image orientation, and the
reliability of prediction confidence scores.

This project was developed as part of ENG2440 — Medical Imaging and AI
in Healthcare at Mohamed bin Zayed University of Artificial Intelligence
(MBZUAI).

## Project Documentation

- [Full Research Report](docs/report.pdf)
- [Project Presentation](docs/presentation.pdf)

## Research Questions

1. Does including follow-up X-rays improve fracture detection on initial
   examination images?
2. Does including cast-tagged follow-up images provide additional benefits?
3. Does patient-uniform sampling improve performance compared to
   image-uniform sampling?
4. How does detection performance vary across patient and image
   characteristics?
5. How well do the trained models generalize to an independent dataset?
6. How sensitive are the models to differences in image orientation?
7. How closely do prediction confidence scores reflect observed correctness
   on the internal and external datasets?

## Datasets

### GRAZPEDWRI-DX

[GRAZPEDWRI-DX](https://doi.org/10.6084/m9.figshare.14825193) is a
pediatric wrist X-ray dataset used for model training, validation,
and internal testing.

Following eligibility screening, the study includes 13,880 images
from 4,713 patients.

| Dataset characteristic | Count |
|---|---:|
| Original images | 20,327 |
| Eligible images | 13,880 |
| Initial examination images | 10,350 |
| Eligible follow-up images | 3,530 |
| Cast-tagged follow-up images | 2,222 |
| Eligible patients | 4,713 |
| Excluded images | 6,447 |

The dataset is divided into patient-disjoint training, validation,
and test sets.

| Split | Patients |
|---|---:|
| Training | 3,299 |
| Validation | 707 |
| Test | 707 |

Validation and testing use only initial examination images.
The same patient split and evaluation datasets are used across
all six experiments.

The eligibility and splitting procedures are documented in:

- [Eligibility rules](docs/eligibility_rules.md)
- [Patient splitting rules](docs/splitting_rules.md)
- [Patient split manifest](docs/patient_splits.csv)

### FracAtlas

FracAtlas is used as an independent external evaluation dataset.

A fixed subset of 783 wrist X-rays is manually selected from the
original dataset.

| Dataset characteristic | Count |
|---|---:|
| Selected images | 783 |
| Images with annotated fractures | 207 |
| Images without annotated fractures | 576 |
| Annotated fractures | 254 |

All trained models are evaluated on this subset without retraining,
fine-tuning, or adjusting their confidence thresholds.

An additional exploratory experiment evaluates the same images
after applying a uniform 180-degree rotation to both the images
and their bounding box annotations.

## Experimental Design

Six experiments investigate the effects of training dataset
composition and sampling strategy.

| Experiment | Training dataset | Sampling strategy |
|---|---|---|
| A | Initial images only | Image-uniform |
| B | Initial images only | Patient-uniform |
| C | Initial + non-cast-tagged follow-up images | Image-uniform |
| D | Initial + non-cast-tagged follow-up images | Patient-uniform |
| E | Initial + all eligible follow-up images | Image-uniform |
| F | Initial + all eligible follow-up images | Patient-uniform |

### Training Dataset Composition

| Training dataset | Initial images | Follow-up images | Total |
|---|---:|---:|---:|
| Initial only | 7,273 | 0 | 7,273 |
| Initial + non-cast follow-up | 7,273 | 926 | 8,199 |
| Initial + all eligible follow-up | 7,273 | 2,464 | 9,737 |

All training datasets contain the same 3,299 patients and
7,273 initial examination images.

### Sampling Strategies

- **Image-uniform sampling:** Every image in the training dataset
  has an equal probability of being sampled.
- **Patient-uniform sampling:** A patient is sampled uniformly,
  followed by a uniformly sampled image belonging to that patient.

Both strategies sample with replacement and use the same number
of image samples per epoch to maintain a consistent training budget.

### Training Configuration

| Parameter | Value |
|---|---|
| Architecture | YOLOv8s |
| Initialization | COCO-pretrained weights |
| Image size | 1024 × 1024 |
| Batch size | 32 |
| Epochs | 50 |
| Samples per epoch | 8,000 |
| Samples per training run | 400,000 |
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Weight decay | 0.0005 |
| Training seeds | 17, 29, 43 |
| Total trained models | 18 |

All experiments use the same training configuration and
augmentation settings.

## Image Preprocessing

The original 16-bit GRAZPEDWRI-DX images are converted to
8-bit images using percentile-based intensity normalization.

Image intensities are clipped to the 1st and 99th percentiles
and scaled to the range of 0–255.

Fracture annotations are converted from the original annotation
format to YOLO bounding box format.

Image dimensions and annotation alignment are preserved during
preprocessing.

## Evaluation

Model performance is assessed using:

- Precision
- Recall
- F1 score
- mAP50
- mAP50-95

For each training run, the checkpoint with the highest validation
mAP50-95 is selected.

The detection confidence threshold for each trained model is
selected by maximizing F1 on the internal validation dataset.

This threshold is subsequently frozen and used for internal
and external testing.

| Evaluation setting | Value |
|---|---|
| Minimum confidence for AP calculation | 0.001 |
| NMS IoU threshold | 0.70 |
| Detection matching IoU threshold | 0.50 |
| Maximum detections per image | 300 |

Precision, recall, and F1 are calculated at the frozen
validation confidence threshold. Average precision metrics
are calculated using the standard Ultralytics evaluation procedure.

Calibration is assessed using Expected Calibration Error (ECE) and
reliability diagrams. Unlike precision, recall, and F1 at the selected
confidence threshold, calibration uses all saved predictions with
confidence scores of at least 0.001. Prediction correctness is determined
by confidence-ordered, one-to-one bounding box matching at IoU ≥ 0.5.

## Results

The detection metrics below are mean scores across the three training
seeds of each experiment. Calibration results include the mean and
standard deviation across seeds.

### Internal Test Performance

| Experiment | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| A | 93.97% | 84.38% | 88.88% | 93.20% | 55.68% |
| B | 93.29% | 83.08% | 87.85% | 91.98% | 54.52% |
| C | 94.12% | 84.42% | 88.98% | 93.12% | 54.93% |
| D | 93.98% | 84.15% | 88.79% | 93.02% | 55.48% |
| E | **94.23%** | 85.26% | **89.51%** | 93.38% | 55.74% |
| F | 93.18% | **86.09%** | 89.49% | **93.41%** | **55.97%** |

Including all eligible follow-up images generally improves
internal detection performance. Experiments E and F achieve
the strongest overall results.

Patient-uniform sampling does not consistently improve
performance, and its effectiveness depends on the composition
of the training dataset.

### External Test Performance

| Experiment | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| A | 10.48% | 0.66% | 1.23% | 0.88% | 0.27% |
| B | 0.44% | 0.13% | 0.20% | 0.33% | 0.10% |
| C | 46.67% | 0.52% | 1.04% | 1.19% | 0.39% |
| D | 4.75% | 0.39% | 0.72% | 0.41% | 0.11% |
| E | 27.78% | 0.66% | 1.28% | 1.32% | 0.38% |
| F | 60.68% | 0.66% | 1.28% | 2.54% | 0.83% |

Despite strong internal performance, all six experiments
experience severe performance degradation on FracAtlas.

The extremely low recall demonstrates that the models miss
the vast majority of annotated fractures in the external dataset.

### External Performance After 180-Degree Rotation

| Experiment | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| A | 29.52% | **7.61%** | **11.71%** | 6.77% | 2.27% |
| B | 13.77% | 4.20% | 5.80% | 3.23% | 0.98% |
| C | 24.39% | 2.76% | 4.93% | 4.21% | 1.47% |
| D | 26.12% | 5.25% | 8.18% | 5.37% | 1.67% |
| E | **47.95%** | 3.28% | 6.13% | 10.04% | 3.05% |
| F | 40.00% | 6.04% | 10.19% | **12.52%** | **3.80%** |

Rotating the external images improves recall, F1, mAP50,
and mAP50-95 for all 18 trained models.

Experiment F achieves the largest mAP50 improvement,
increasing from 2.54% to 12.52%.

These exploratory results demonstrate sensitivity to image
orientation. However, rotation alone is insufficient to
achieve effective external fracture detection.

### Calibration Results

Expected Calibration Error (ECE) measures how closely prediction confidence
agrees with observed correctness. We divide predictions into 10 equal-width
confidence intervals and calculate the weighted average of the absolute
difference between mean confidence and the fraction of correct predictions
in each interval. The weight is the number of predictions in that interval
divided by the total number of predictions.

ECE is calculated separately for each model and reported as mean ± standard
deviation across the three training seeds. Lower ECE indicates closer
agreement between confidence and correctness.

| Experiment | Internal test ECE | Original FracAtlas ECE | Rotated FracAtlas ECE |
|---|---:|---:|---:|
| A | 3.80% ± 0.41% | 2.10% ± 0.80% | 3.09% ± 0.83% |
| B | 3.70% ± 1.63% | 2.04% ± 1.44% | 3.49% ± 1.71% |
| C | 5.66% ± 0.26% | 2.28% ± 0.63% | 2.73% ± 0.51% |
| D | 3.14% ± 0.70% | 1.40% ± 0.44% | 1.88% ± 0.62% |
| E | 4.02% ± 1.96% | 2.41% ± 1.07% | 4.69% ± 2.95% |
| F | 4.55% ± 0.10% | 2.97% ± 1.27% | 3.59% ± 2.15% |

The original FracAtlas dataset has lower mean ECE across all six experiments
than the internal test dataset, despite much worse detection performance.
To understand this result, we combine predictions from all 18 models for
each dataset and examine the lowest confidence interval.

| Dataset | Predictions with confidence ≤ 10% | Calibration gap within that interval |
|---|---:|---:|
| Internal test | 78.81% | 0.58 percentage points |
| Original FracAtlas | 94.35% | 0.56 percentage points |
| Rotated FracAtlas | 91.51% | 1.17 percentage points |

The internal test and original FracAtlas datasets have similar calibration
gaps in the lowest confidence interval. However, the remaining intervals,
where larger gaps are observed, contain 21.19% of internal test predictions
compared with only 5.65% of original FracAtlas predictions. This difference
in weighting helps explain the lower ECE on FracAtlas. These combined
prediction statistics support the interpretation but are not an exact
breakdown of the separately calculated model ECE values.

The reliability diagrams show that predictions on the internal test dataset
are generally underconfident at higher confidence levels, whereas predictions
on the original FracAtlas dataset are generally overconfident at higher
confidence levels. Each diagram combines predictions from the three models
of its experiment for each evaluation dataset.

After rotation, detection performance improves, but mean ECE increases
across all six experiments. Lower ECE therefore does not necessarily
indicate better detection performance.

## Additional Analysis

The analysis notebook investigates detection performance
beyond aggregate evaluation metrics.

### Subgroup Analysis

Performance is examined across:

- Patient age groups
- Gender
- Image projections
- Relative fracture bounding box sizes

Recall and F1 are consistently lower among older patients,
male patients, and lateral projections. Smaller annotated
fracture regions are also more difficult to detect.

### Error Analysis

False-positive predictions are categorized into:

- Localization errors
- Duplicate detections
- Unrelated predictions

False negatives are categorized into:

- Low-confidence predictions
- Localization errors
- Matching conflicts
- No overlapping predictions

Most false negatives on the internal test dataset are
associated with predictions that sufficiently overlap an
annotated fracture but fall below the frozen confidence threshold.

Quantitative error analysis is accompanied by visual examples
of successful detections, false positives, and missed fractures.

## Repository Structure

```text
hindsight/
├── checkpoints/
│   └── <experiment>_seed<seed>/
│       ├── args.yaml
│       ├── results.csv
│       └── weights/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── preprocessed/
│   ├── experiments/
│   └── external/
├── docs/
│   ├── eligibility_rules.md
│   ├── experiment_log.md
│   ├── patient_splits.csv
│   ├── presentation.pdf
│   ├── report.pdf
│   ├── splitting_rules.md
│   └── fractatlas/
│       └── final_selected.txt
├── models/
│   └── pretrained/
├── notebooks/
│   └── hindsight.ipynb
├── results/
│   ├── validation/
│   ├── test/
│   ├── fracatlas/
│   └── fracatlas_rotated/
├── scripts/
│   ├── build_cohort.py
│   ├── split_patients.py
│   ├── preprocess_images.py
│   ├── convert_annotations.py
│   ├── prepare_datasets.py
│   ├── prepare_fracatlas.py
│   ├── train.py
│   ├── validate.py
│   ├── test.py
│   ├── test_fracatlas.py
│   └── test_fracatlas_rotated.py
├── src/
│   ├── dataset.py
│   ├── sampler.py
│   ├── trainer.py
│   └── evaluation.py
├── requirements.txt
├── .gitignore
└── README.md
```

Raw datasets, generated datasets, and model weights are
excluded from version control. The tree shows the full local project
layout, including directories created during reproduction.

The [experiment log](docs/experiment_log.md) documents the research
questions, experimental configurations, results, and interpretations.

## Installation

The experiments were conducted using Python 3.11,
PyTorch 2.11.0 with CUDA 12.8, and Ultralytics 8.4.216
on NVIDIA RTX 5000 Ada Generation GPUs.

Create and activate a Python virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the CUDA-enabled PyTorch build:

```bash
pip install torch==2.11.0 torchvision==0.26.0 \
    --index-url https://download.pytorch.org/whl/cu128
```

Install the remaining project dependencies:

```bash
pip install -r requirements.txt
```

Verify GPU availability:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

The current training and evaluation scripts require
a CUDA-compatible NVIDIA GPU.

All subsequent commands should be executed from the
repository root unless otherwise specified.

## Reproducing the Experiments

### 1. Download the Datasets

Download the original GRAZPEDWRI-DX dataset from
[Figshare](https://doi.org/10.6084/m9.figshare.14825193).

Extract the metadata, image archives, and annotation archive
into the following directory structure:

```text
data/raw/
├── dataset.csv
├── images_part1/
├── images_part2/
├── images_part3/
├── images_part4/
└── folder_structure/
    └── supervisely/
        └── wrist/
            └── ann/
```

Download FracAtlas from its official dataset distribution
and extract it into:

```text
data/external/fracatlas/
├── dataset.csv
├── Annotations/
│   └── YOLO/
└── images/
    ├── Fractured/
    └── Non_fractured/
```

The original datasets should remain unchanged.

### 2. Download Pretrained Weights

```bash
mkdir -p models/pretrained

wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt \
    -O models/pretrained/yolov8s.pt
```

### 3. Prepare the Internal Datasets

Run the following scripts sequentially:

```bash
python scripts/build_cohort.py
python scripts/split_patients.py
python scripts/preprocess_images.py
python scripts/convert_annotations.py
python scripts/prepare_datasets.py
```

These scripts construct the eligible cohort, establish the
fixed patient split, preprocess images, convert annotations,
and generate the training, validation, and test manifests.

The generated YOLO image lists contain absolute paths and
should be regenerated when moving the project to a new machine.
Compare the regenerated patient assignments with `docs/patient_splits.csv`
to confirm that the original split has been reproduced.

### 4. Train the Models

To train an individual experiment across all three seeds:

```bash
python scripts/train.py --experiment A
```

To train all six experiments sequentially:

```bash
for experiment in A B C D E F; do
    python scripts/train.py --experiment "$experiment"
done
```

Each experiment produces three independently trained models.

Training histories, configurations, and model weights are
stored in `checkpoints/`.

### 5. Internal Validation

```bash
for experiment in A B C D E F; do
    python scripts/validate.py --experiment "$experiment"
done
```

Validation selects the confidence threshold for each trained
model and saves the evaluation results in `results/validation/`.

### 6. Internal Testing

```bash
for experiment in A B C D E F; do
    python scripts/test.py --experiment "$experiment"
done
```

Internal testing uses the frozen confidence thresholds
selected during validation.

Results are stored in `results/test/`.

### 7. External Dataset Preparation

```bash
python scripts/prepare_fracatlas.py
```

This script prepares the fixed subset of 783 wrist X-rays
using the filenames listed in:

```text
docs/fractatlas/final_selected.txt
```

The prepared dataset is stored in:

```text
data/external/fractatlas_wrist/
```

### 8. External Testing

```bash
for experiment in A B C D E F; do
    python scripts/test_fracatlas.py --experiment "$experiment"
done
```

Results are stored in `results/fracatlas/`.

### 9. Orientation Sensitivity Experiment

```bash
python scripts/test_fracatlas_rotated.py
```

This script rotates the external wrist images and corresponding
bounding boxes by 180 degrees and evaluates all 18 trained models.

The rotated dataset is stored in `data/external/fracatlas_rotated/`,
and evaluation results are stored in `results/fracatlas_rotated/`.

The original external dataset and evaluation results remain unchanged.

## Reproducibility

The dataset is split at the patient level using a fixed random
seed of 42. The exact patient assignments are saved in
`docs/patient_splits.csv`.

Each experimental configuration is trained using three fixed
random seeds: 17, 29, and 43.

All experiments use the same pretrained weights, training
settings, augmentation settings, sampling budget, and evaluation
datasets. Only the training dataset composition and sampling
strategy vary between experiments.

Deterministic training is enabled to reduce randomness during
execution. However, identical numerical results are not guaranteed
across different hardware, CUDA versions, and software environments.

Training configurations, training histories, evaluation results,
and analysis code are included in the repository to support
reproducibility and verification of the reported findings.

## Saved Evaluation Results

Each evaluation run produces four files:

| File | Description |
|---|---|
| `metrics.json` | Evaluation metrics and configuration |
| `curves.json` | Precision-recall and confidence-based curves |
| `confusion.json` | Detection-level TP, FP, and FN counts |
| `predictions.jsonl` | Per-image annotations, predictions, and detection errors |

The saved results support detailed analysis without requiring
additional model inference.

Existing evaluation outputs and checkpoints should be backed up or moved
before retraining or repeating evaluations that refuse to overwrite them.
Validation results contain checkpoint paths specific to the machine where
they were generated. When reproducing evaluation on another machine,
regenerate validation results before running the test scripts.

## Analysis Notebook

The complete analysis is available in:

[notebooks/hindsight.ipynb](notebooks/hindsight.ipynb)

The notebook contains eleven sections:

1. Introduction and Experimental Design
2. Dataset Analysis
3. Image Preprocessing and Annotations
4. Sampling Strategy Analysis
5. Training Analysis
6. Validation Analysis
7. Internal Test Results and Comparative Analysis
8. Subgroup Analysis
9. Error Analysis
10. External Evaluation on FracAtlas
    - Effect of Image Orientation on External Performance
    - Calibration Analysis
11. Discussion and Conclusion

The notebook uses saved training histories and evaluation results
rather than retraining models.

To execute all notebook cells, the original and prepared datasets
must also be available locally.

## Limitations

- Only three training seeds are used per experiment; no formal
  statistical significance tests are conducted.
- Follow-up eligibility is inferred from study ordering and
  available metadata rather than confirmed injury histories.
- The causes of subgroup performance differences are not established.
- External evaluation reveals substantial limitations in
  generalization.
- The rotation experiment is exploratory and applies a uniform
  transformation rather than correcting individual image orientations.
- Other potential contributors to external performance degradation,
  including intensity differences and anatomical coverage,
  have not been independently isolated.
- Calibration is measured using saved predicted bounding boxes with
  confidence scores of at least 0.001. It does not directly account for
  fractures that received no matching prediction.

## Future Work

Future research could investigate anatomical orientation
standardization, intensity normalization, wrist-focused cropping,
rotation augmentation, improved small-fracture detection, more reliable
confidence scores across datasets, and training on more diverse datasets.

Independent external validation and larger experimental studies
are necessary before considering clinical deployment.

## Conclusion

Including follow-up X-rays can improve pediatric wrist fracture
detection on the internal test dataset, while the effectiveness
of patient-uniform sampling depends on training dataset composition.

External evaluation reveals severe limitations in model
generalization. Although rotating external images improves
detection performance, a substantial gap between internal
and external performance remains.

Calibration results further show that lower ECE does not necessarily
indicate better detection performance. Both calibration and detection
metrics are needed to assess model reliability.

These findings highlight the importance of consistent preprocessing,
robustness to differences between datasets, reliable confidence scores,
and independent external validation in medical imaging research.

## Dataset Licensing

Both datasets are licensed under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license:

- [GRAZPEDWRI-DX](https://doi.org/10.6084/m9.figshare.14825193) — [Nagy et al. (2022)](https://doi.org/10.1038/s41597-022-01328-z).
- [FracAtlas](https://doi.org/10.6084/m9.figshare.22363012) — [Ismail et al. (2023)](https://doi.org/10.1038/s41597-023-02432-4).

Radiographs reproduced in the report, presentation, and analysis notebook
are attributed to their original dataset creators. Where applicable, images
have been intensity-normalized, annotated with bounding boxes, or rotated
for experimental analysis and visualization.

The dataset licenses apply to the source dataset materials. Raw datasets
are not redistributed in this repository. Patient re-identification is
prohibited for GRAZPEDWRI-DX.

## References

- [GRAZPEDWRI-DX Dataset](https://doi.org/10.6084/m9.figshare.14825193)
- [FracAtlas: A Dataset for Fracture Classification, Localization and Segmentation of Musculoskeletal Radiographs](https://doi.org/10.1038/s41597-023-02432-4)
- [Ultralytics YOLOv8 Documentation](https://docs.ultralytics.com/models/yolov8/)

## Disclaimer

This project is intended for academic and research purposes only.
The trained models have not been clinically validated and are
not intended for clinical diagnosis or decision-making.