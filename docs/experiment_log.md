# Hindsight — Experiment Log

ENG2440 — Medical Imaging & AI in Healthcare

## 1. Scope and experimental controls

This log records the main experiments and subsequent investigations conducted for Hindsight, a pediatric wrist fracture detection project. It connects the research questions, experimental configurations, observed results and interpretations to the saved run outputs. It is a consolidated record prepared after execution, not a record registered before the experiments began. Questions below summarize the comparisons; the orientation study and calibration analysis were conducted after external evaluation.

The primary objective is to determine whether including eligible follow-up radiographs in training, and changing the sampling strategy, improves detection on initial examination radiographs.

All internal experiments use the same patient-level split (seed 42), with no patient shared between splits, with 3,299 training, 707 validation and 707 test patients. The validation and test sets contain 1,543 and 1,534 initial images, respectively. All training configurations retain the same 7,273 initial images. Follow-up eligibility is based on metadata and study ordering, not confirmed injury continuity.

### Shared training configuration

| Setting | Value |
|---|---|
| Model | COCO-pretrained YOLOv8s weights |
| Training seeds | 17, 29, 43 |
| Epochs | 50 |
| Image samples per epoch | 8,000, with replacement |
| Total image samples per training run | 400,000 |
| Batch size | 32 |
| Image size | 1024 × 1024 pixels |
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Learning rate schedule | Linear learning rate decay |
| Warmup epochs | 3 |
| Early stopping | Disabled |
| Weight decay | 0.0005 |
| Augmentation | Horizontal flip probability of 50%; rotation up to ±5 degrees; translation up to 5% of image dimensions in either direction; scaling up to ±10%; brightness variation up to ±10%. Other geometric, color and image-mixing augmentations are disabled. |
| Checkpoint selection | `best.pt` selected based on the highest validation mAP50-95 |
| Detection confidence threshold | Selected per model by maximizing internal validation F1, then frozen |
| Evaluation | Precision, recall and F1 at frozen threshold and IoU 0.50; mAP50 and mAP50-95 using Ultralytics evaluation |
| Minimum prediction confidence for AP calculation | 0.001 |
| NMS IoU threshold | 0.70 |
| Maximum detections per image | 300 |

The six configurations are trained independently with each of the three seeds, yielding 18 runs. Sampling with replacement and the fixed number of draws keep the total number of image samples during training consistent, although the number of unique images and the number of times individual patients are represented differs. Detailed configurations and epoch histories are saved in each run directory. The final notebook loads 18 training histories containing 900 epoch records in total. Random seeds support reproducibility but do not by themselves guarantee exactly identical numerical results across hardware and software environments.

## 2. Run register

| Experiment | Training images | Sampling | Image count | Run identifiers |
|---|---|---|---:|---|
| A (baseline) | Initial only | Image-uniform | 7,273 | A_seed17, A_seed29, A_seed43 |
| B | Initial only | Patient-uniform | 7,273 | B_seed17, B_seed29, B_seed43 |
| C | Initial + non-cast-tagged follow-ups | Image-uniform | 8,199 | C_seed17, C_seed29, C_seed43 |
| D | Initial + non-cast-tagged follow-ups | Patient-uniform | 8,199 | D_seed17, D_seed29, D_seed43 |
| E | Initial + all eligible follow-ups | Image-uniform | 9,737 | E_seed17, E_seed29, E_seed43 |
| F | Initial + all eligible follow-ups | Patient-uniform | 9,737 | F_seed17, F_seed29, F_seed43 |

Image-uniform sampling gives each image equal probability. Patient-uniform sampling first samples a patient uniformly, then an image from that patient uniformly.

For each identifier `<run>`, the evidence is located at:

| Evidence | Path relative to repository root |
|---|---|
| Training configuration | `checkpoints/<run>/args.yaml` |
| Training history | `checkpoints/<run>/results.csv` |
| Selected checkpoint (local, excluded from Git) | `checkpoints/<run>/weights/best.pt` |
| Validation | `results/validation/<run>/` |
| Internal test | `results/test/<run>/` |
| External wrist test | `results/fracatlas/<run>/` |
| Rotated external wrist test | `results/fracatlas_rotated/<run>/` |

Each evaluation directory contains `metrics.json`, `curves.json`, `confusion.json` and `predictions.jsonl`. The analysis notebook is `notebooks/hindsight.ipynb`. All paths are relative to the repository root. Run identifiers in the comparisons below refer to all three seeds unless stated otherwise.

## 3. Internal test results

Table 1 reports mean ± sample standard deviation across three training seeds, in percent. These are descriptive summaries, not confidence intervals or significance tests. All subsequent internal comparisons refer to this table and `results/test/`.

| Experiment | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| A | 93.97 ± 1.75 | 84.38 ± 2.47 | 88.88 ± 0.72 | 93.20 ± 0.20 | 55.68 ± 0.54 |
| B | 93.29 ± 2.97 | 83.08 ± 1.72 | 87.85 ± 0.87 | 91.98 ± 1.25 | 54.52 ± 1.37 |
| C | 94.12 ± 1.56 | 84.42 ± 2.49 | 88.98 ± 0.96 | 93.12 ± 0.40 | 54.93 ± 0.65 |
| D | 93.98 ± 0.85 | 84.15 ± 0.56 | 88.79 ± 0.52 | 93.02 ± 0.21 | 55.48 ± 0.55 |
| E | 94.23 ± 1.00 | 85.26 ± 0.36 | 89.51 ± 0.44 | 93.38 ± 0.25 | 55.74 ± 0.07 |
| F | 93.18 ± 0.24 | 86.09 ± 1.04 | 89.49 ± 0.59 | 93.41 ± 0.62 | 55.97 ± 0.42 |

### 3.1 Baseline — Experiment A

- **Question:** How well does a standard YOLOv8s detector trained on initial examinations alone perform on unseen patients?
- **Configuration:** Initial-only training with image-uniform sampling; shared settings above.
- **Runs:** A_seed17, A_seed29, A_seed43.
- **Result:** Mean F1 88.88%, recall 84.38%, mAP50 93.20% and mAP50-95 55.68%.
- **Interpretation:** The baseline provides a strong internal reference against which follow-up inclusion and sampling changes can be assessed. High internal performance is not evidence of clinical readiness or external generalization.

### 3.2 Follow-up inclusion

- **Hypothesis:** Additional eligible follow-up images may improve detection on initial examinations by increasing the diversity of training examples.
- **Configuration:** Compare A → C → E under image-uniform sampling, and B → D → F under patient-uniform sampling. Keep the split, architecture, training budget, augmentations and evaluation procedure fixed.
- **Runs:** A–F, all three seeds.

| Comparison | Change in recall (pp) | Change in F1 (pp) | Change in mAP50-95 (pp) |
|---|---:|---:|---:|
| A → C | +0.04 | +0.10 | -0.75 |
| A → E | +0.87 | +0.63 | +0.06 |
| B → D | +1.07 | +0.94 | +0.96 |
| B → F | +3.01 | +1.64 | +1.45 |

Changes are computed from the unrounded means in the notebook, then rounded to two decimal places, and expressed in percentage points (pp).

- **Result:** Including all eligible follow-ups improves F1 in all three corresponding training seeds for both sampling strategies. Under patient-uniform sampling, B → F also improves recall and mAP50-95 across all three seeds.
- **Interpretation:** All eligible follow-ups provide more consistent internal benefits than non-cast-tagged follow-ups alone. The benefit is larger under patient-uniform sampling. These comparisons do not isolate whether improvements arise from image diversity, additional positive examples or changes in exposure distributions.

### 3.3 Including cast-tagged follow-ups

- **Question:** Does including cast-tagged follow-up images provide additional benefits beyond non-cast-tagged follow-ups?
- **Configuration:** Compare C → E and D → F. Add 1,538 eligible cast-tagged training follow-ups while preserving the corresponding sampling strategy and fixed training budget. Initial images are unchanged.
- **Runs:** C, D, E, F, all three seeds.

| Comparison | Change in recall (pp) | Change in F1 (pp) | Change in mAP50-95 (pp) |
|---|---:|---:|---:|
| C → E | +0.83 | +0.53 | +0.81 |
| D → F | +1.94 | +0.70 | +0.50 |

- **Result:** Both comparisons improve mean recall, F1 and mAP50-95. The mAP50-95 improvement occurs in all three corresponding training seeds for both comparisons. D → F also improves recall and F1 in all three corresponding training seeds.
- **Interpretation:** Excluding all cast-tagged follow-ups is not necessarily beneficial. The results support retaining these eligible examples in this dataset, but cannot establish that the cast itself causes the improvement. Cast inclusion also changes the number and distribution of training images.

### 3.4 Patient-uniform sampling

- **Hypothesis:** Giving patients equal sampling probability may reduce dominance by patients with many images and improve detection performance.
- **Configuration:** Compare A → B, C → D and E → F. Within each pair, hold training images and the overall number of draws fixed; change only the sampling strategy.
- **Runs:** A–F, all three seeds.

| Comparison | Change in precision (pp) | Change in recall (pp) | Change in F1 (pp) | Change in mAP50-95 (pp) |
|---|---:|---:|---:|---:|
| A → B | -0.67 | -1.31 | -1.03 | -1.16 |
| C → D | -0.14 | -0.28 | -0.19 | +0.55 |
| E → F | -1.05 | +0.83 | -0.02 | +0.24 |

- **Result:** Patient-uniform sampling reduces recall and F1 for all three corresponding training seeds in the initial-only setting. With all eligible follow-ups, it improves mean recall and mAP50-95 while mean precision declines and F1 remains nearly unchanged.
- **Interpretation:** Patient-uniform sampling is not universally superior. Its effect depends on training dataset composition. Experiment E has the highest mean precision and F1, while F has the highest mean recall and AP metrics. These are descriptive rankings, not statistically established superiority or a test-based deployment selection.

## 4. Subgroup analysis

- **Question:** Does internal detection performance vary across clinically relevant patient and image characteristics?
- **Configuration:** Analyze saved internal test predictions at the original frozen thresholds, without retraining or adjusting thresholds by subgroup. Compare age groups, gender, projection and relative fracture bounding box area across all six configurations.
- **Runs:** A–F, all three seeds; `results/test/<run>/predictions.jsonl`, internal metadata and notebook Section 8.

| Subgroup | Test sample counts | Observed result |
|---|---|---|
| Age | Under 6: 198 images; 6 to under 12: 671; 12 and above: 665 | Older patients have lower recall and F1 across configurations. |
| Gender | Male: 787 images; female: 747 | Female patients have higher precision, recall and F1 across configurations. |
| Projection | Frontal: 754 images; lateral: 773; oblique: 7 | Frontal performance exceeds lateral performance; oblique images are excluded from the projection comparison because of the small sample. |
| Relative fracture area | Under 1%: 174 boxes; 1% to under 2%: 380; at least 2%: 287 | Small fracture regions are harder to detect; medium regions perform best. |

- **Additional investigation:** Test images from male patients have a higher mean recorded age than those from female patients (11.52 vs. 10.47 years). The proportions of images from patients aged 12 or older were 48.79% and 37.62%, respectively. Fracture annotation frequencies and bounding box sizes were also examined.
- **Interpretation:** Aggregate metrics conceal systematic performance differences. Age composition may partly explain the observed gender difference, but no causal explanation has been established. Counts are images or boxes, not independent patient counts; subgroup findings are descriptive.

## 5. Detection error analysis

- **Question:** What kinds of detection failures account for false positives and missed fractures?
- **Configuration:** Analyze internal test predictions using frozen confidence thresholds and IoU 0.50 matching. Classify false positives by maximum ground-truth overlap (localization, duplicate or unrelated). Classify false negatives using matching conflicts, low-confidence overlapping predictions, localization failures or no overlapping prediction. Examine representative qualitative cases from F_seed17.
- **Runs:** A–F, all three seeds; `results/test/<run>/predictions.jsonl`, `confusion.json`; notebook Section 9.
- **Result:** Localization and unrelated predictions together account for approximately 78–92% of false positives across configurations. Approximately 80–82% of false negatives are associated with sufficiently overlapping predictions below the frozen confidence threshold. Qualitative examples show successful detections, false positives and missed fractures.
- **Interpretation:** Many missed fractures are associated with low-confidence predictions rather than complete absence of overlapping candidates. Lowering the threshold could increase detection sensitivity but also increase false positives; no threshold is retuned on the test set. This matters clinically because missed fractures and unnecessary alerts carry different costs. A clinical operating point would require independent validation.

## 6. External generalization — FracAtlas

- **Hypothesis / question:** Do models trained on GRAZPEDWRI-DX retain detection performance on an independent wrist radiograph dataset?
- **Configuration:** Evaluate all 18 trained model checkpoints without further training on the fixed, manually selected FracAtlas wrist subset (783 images, 207 with annotated fractures, 254 fracture boxes). Retain original JPEG images and corresponding YOLO annotations. Use the internal validation-selected confidence thresholds and the same detection evaluation settings. No external model selection, fine-tuning or threshold optimization is performed for this comparison.
- **Runs:** A–F, all three seeds; `results/fracatlas/<run>/`.
- **Subset record:** `docs/fractatlas/final_selected.txt`; preparation script: `scripts/prepare_fracatlas.py`; evaluation script: `scripts/test_fracatlas.py`.

Table 2. External performance (mean ± sample SD, percent).

| Experiment | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| A | 10.48 ± 14.22 | 0.66 ± 0.82 | 1.23 ± 1.55 | 0.88 ± 0.88 | 0.27 ± 0.27 |
| B | 0.44 ± 0.77 | 0.13 ± 0.23 | 0.20 ± 0.35 | 0.33 ± 0.22 | 0.10 ± 0.06 |
| C | 46.67 ± 50.33 | 0.52 ± 0.45 | 1.04 ± 0.90 | 1.19 ± 0.96 | 0.39 ± 0.29 |
| D | 4.75 ± 6.20 | 0.39 ± 0.39 | 0.72 ± 0.74 | 0.41 ± 0.16 | 0.11 ± 0.04 |
| E | 27.78 ± 4.81 | 0.66 ± 0.23 | 1.28 ± 0.44 | 1.32 ± 0.56 | 0.38 ± 0.12 |
| F | 60.68 ± 42.62 | 0.66 ± 0.23 | 1.28 ± 0.43 | 2.54 ± 2.08 | 0.83 ± 0.66 |

- **Result:** Severe performance degradation occurs across all configurations. For example, F has mean internal recall of 86.09% and external recall of 0.66%, while mAP50 falls from 93.41% to 2.54%. F detects approximately 1.67 of 254 annotated fractures per run on average. The proportion of images with annotated fractures differs between the internal and external sets (42.96% versus 26.44%). External precision can appear high when very few detections are made, so it must be interpreted alongside recall and detection counts.
- **Interpretation:** Strong performance on the internal test set does not generalize to FracAtlas. Visual inspection suggests differences in orientation, intensity, anatomical coverage and apparent anatomical maturity; their individual contributions are not isolated. Calibration is assessed separately in Section 8. The saved protocol and outputs document the evaluation, but this retrospective log does not establish the date of protocol finalization.

## 7. Exploratory orientation sensitivity and mitigation

- **Stage:** Additional investigation motivated by the external evaluation results.
- **Question:** Could differences in radiograph orientation contribute to the poor external performance?
- **Configuration:** Apply a uniform 180-degree rotation to every selected external wrist image, save rotated images as PNG, and transform each normalized YOLO box center from `(x, y)` to `(1-x, 1-y)` while retaining width and height. Evaluate the same 18 checkpoints, same image subset and same frozen thresholds. No retraining or threshold adjustment is performed.
- **Runs:** A–F, all three seeds; compare `results/fracatlas/<run>/` against `results/fracatlas_rotated/<run>/`.
- **Implementation:** `scripts/test_fracatlas_rotated.py`; notebook Section 10.1.

Table 3. Rotated external performance (mean ± sample SD, percent).

| Experiment | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| A | 29.52 ± 2.80 | 7.61 ± 4.34 | 11.71 ± 5.81 | 6.77 ± 1.45 | 2.27 ± 0.56 |
| B | 13.77 ± 7.89 | 4.20 ± 2.17 | 5.80 ± 1.65 | 3.23 ± 1.18 | 0.98 ± 0.35 |
| C | 24.39 ± 3.58 | 2.76 ± 0.79 | 4.93 ± 1.30 | 4.21 ± 0.87 | 1.47 ± 0.41 |
| D | 26.12 ± 9.52 | 5.25 ± 3.01 | 8.18 ± 4.20 | 5.37 ± 1.11 | 1.67 ± 0.40 |
| E | 47.95 ± 15.85 | 3.28 ± 1.27 | 6.13 ± 2.32 | 10.04 ± 1.73 | 3.05 ± 0.24 |
| F | 40.00 ± 3.74 | 6.04 ± 4.14 | 10.19 ± 6.39 | 12.52 ± 4.81 | 3.80 ± 1.50 |

Table 4. Change from original to rotated external evaluation (percentage points; computed from unrounded means in the notebook).

| Experiment | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| A | +19.04 | +6.96 | +10.48 | +5.89 | +2.00 |
| B | +13.32 | +4.07 | +5.60 | +2.90 | +0.88 |
| C | -22.28 | +2.23 | +3.90 | +3.02 | +1.08 |
| D | +21.36 | +4.86 | +7.46 | +4.96 | +1.57 |
| E | +20.17 | +2.62 | +4.85 | +8.72 | +2.67 |
| F | -20.68 | +5.38 | +8.92 | +9.98 | +2.97 |

- **Result:** Mean recall, F1 and both AP metrics improve in every configuration, although precision decreases for C and F. F achieves the largest mAP50 improvement, from 2.54% to 12.52%. A achieves the highest rotated recall and F1 and the largest F1 improvement. Comparing each trained model before and after rotation confirms improvements in recall, F1, mAP50 and mAP50-95 for all 18 individual models (three out of three seeds in every configuration). Precision improves in 3/3 seeds for A, B and D, 2/3 for E, and 1/3 for C and F. The notebook verifies matching run identifiers and confidence thresholds between original and rotated evaluations.
- **Interpretation:** The models are sensitive to the transformation, and orientation is a plausible contributor to external failure. However, performance remains poor. The uniform rotation is not individual anatomical orientation correction, and the encoding pipeline also changes from JPEG input to PNG output. Because the investigation was motivated by the external results and uses the same external subset, it is exploratory rather than a mitigation validated on an independent held-out external test set. The original external results remain the primary external evaluation.

### Other exploratory runs

A preliminary full FracAtlas evaluation and its rotated counterpart were also performed using F_seed17, including anatomical regions outside the wrist. These were not retained in the final wrist-focused evaluation package. They are not used as primary evidence or pooled with the wrist-subset comparisons. The associated scripts and outputs were removed during repository cleanup, so those runs are not independently reproducible from the retained artifacts.

## 8. Calibration analysis

- **Question:** Do the confidence scores of predicted fracture boxes reflect how often those predictions are correct? How does calibration change on the external dataset and after rotation?
- **Configuration:** Use all saved predicted bounding boxes with confidence scores of at least 0.001, after non-maximum suppression. Reconstruct correctness using confidence-ordered one-to-one matching to annotated fractures at IoU ≥ 0.50, including predictions below the validation-selected confidence threshold. Check that reconstructed correctness agrees with the saved TP and FP labels for predictions above that threshold. No new inference, retraining or threshold adjustment is performed.
- **Runs:** All 18 models on each of the three test datasets (54 evaluation runs). Use `predictions.jsonl` from `results/test/`, `results/fracatlas/` and `results/fracatlas_rotated/`; notebook Section 10.2.

### Measuring calibration

Predictions are divided into 10 equal-width confidence intervals. For each interval, the calibration gap is the absolute difference between the mean confidence and the percentage of predictions that are correct. Expected Calibration Error (ECE) is the weighted average of these gaps, where each interval's weight is its number of predictions (correct and incorrect) divided by the total number of predictions. Lower ECE indicates closer agreement between confidence and observed correctness.

ECE is calculated separately for each trained model. Table 5 reports the mean and sample standard deviation across the three seeds of each experiment. Reliability diagrams combine predictions from the three models of each experiment on each dataset.

Table 5. Expected Calibration Error (mean ± sample standard deviation, percent).

| Experiment | Internal test | Original FracAtlas | Rotated FracAtlas |
|---|---:|---:|---:|
| A | 3.80 ± 0.41 | 2.10 ± 0.80 | 3.09 ± 0.83 |
| B | 3.70 ± 1.63 | 2.04 ± 1.44 | 3.49 ± 1.71 |
| C | 5.66 ± 0.26 | 2.28 ± 0.63 | 2.73 ± 0.51 |
| D | 3.14 ± 0.70 | 1.40 ± 0.44 | 1.88 ± 0.62 |
| E | 4.02 ± 1.96 | 2.41 ± 1.07 | 4.69 ± 2.95 |
| F | 4.55 ± 0.10 | 2.97 ± 1.27 | 3.59 ± 2.15 |

### Explaining the lower external ECE

The original external dataset has lower mean ECE than the internal test dataset in all six experiments, despite much worse detection performance. To investigate this result, predictions from all 18 models are combined separately for each dataset. Table 6 shows the prediction counts and calibration statistics for the lowest confidence interval.

Table 6. Predictions with confidence of 10% or less (combined across 18 models per dataset).

| Dataset | Total saved predictions | Predictions in 0–10% interval (%) | Mean confidence in interval (%) | Correct predictions in interval (%) | Calibration gap (pp) |
|---|---:|---:|---:|---:|---:|
| Internal test | 81,946 | 78.81 | 0.83 | 1.42 | 0.58 |
| Original FracAtlas | 29,421 | 94.35 | 0.95 | 1.51 | 0.56 |
| Rotated FracAtlas | 52,462 | 91.51 | 1.03 | 2.20 | 1.17 |

Calibration gaps are calculated before rounding the displayed confidence and correctness values.

- **Result:** The internal test and original external datasets have similarly small calibration gaps in the 0–10% confidence interval. However, the remaining intervals receive 21.19% of the total prediction weight on the internal test dataset, compared with 5.65% on the original external dataset. Reliability diagrams show larger gaps at higher confidence levels, with internal predictions generally underconfident and original external predictions generally overconfident at those levels. After rotation, mean ECE increases across all six experiments, even though detection performance improves.
- **Interpretation:** The greater concentration of external predictions in an interval with a small calibration gap helps explain the lower external ECE. These combined prediction statistics support the explanation but are not an exact breakdown of the ECE values averaged across individual models. Low ECE does not necessarily indicate effective fracture detection: confidence can be low and consistent with the low frequency of correct predictions. Calibration and detection performance must be interpreted together.
- **Limitation:** This analysis evaluates the confidence of saved predicted boxes, not the probability of detecting every annotated fracture. It does not directly account for fractures with no matching prediction. The results also depend on the minimum saved confidence and the chosen confidence intervals.

## 9. Evidence map and reproducibility notes

| Analysis / report evidence | Notebook section | Supporting files |
|---|---|---|
| Cohort and split | 2–3 | `docs/eligibility_rules.md`, `docs/splitting_rules.md`, `docs/patient_splits.csv`, generated `data/processed/` and `data/experiments/` |
| Sampling and training | 4–5 | `src/sampler.py`, `src/trainer.py`, `scripts/train.py`, `checkpoints/<run>/args.yaml`, `results.csv` |
| Validation and threshold selection | 6 | `scripts/validate.py`, `results/validation/<run>/` |
| Table 1 and controlled comparisons | 7 | `results/test/<run>/metrics.json` |
| Subgroup results | 8 | Internal predictions and dataset metadata |
| Error categories and qualitative examples | 9 | Internal predictions, confusion counts and corresponding images |
| Table 2 and external failure analysis | 10 | `results/fracatlas/<run>/`, selected wrist list |
| Tables 3–4 and rotation comparison | 10.1 | Original and rotated external result directories |
| Tables 5–6 and calibration analysis | 10.2 | Saved predictions from all three test datasets |
| Discussion and limitations | 11 | Evidence from all preceding analyses |

Use `README.md` for setup and reproduction commands. Raw and generated datasets and model weights are excluded from Git; they must be obtained or regenerated separately. Generated YOLO manifests contain absolute paths and should be regenerated on a new machine. Validation metadata also records checkpoint paths; reproduce validation with the corresponding local checkpoints before running test evaluation. Existing output directories should be backed up or moved before rerunning scripts that refuse to overwrite results.

## 10. Overall findings

Including all eligible follow-up images yields the strongest overall internal results in this study, while the benefit of patient-uniform sampling depends on training composition. The internal error and subgroup analyses identify limitations masked by aggregate scores. External testing reveals substantial generalization failure, and the exploratory rotation study shows that an input transformation can improve external results without resolving the underlying performance gap. Calibration analysis shows that lower ECE can accompany substantially worse detection performance, and that rotation improves detection without improving mean ECE. The evidence supports further investigation, not clinical deployment. Each configuration was evaluated using three independent training seeds. The results are descriptive, and no formal statistical significance tests were conducted.
