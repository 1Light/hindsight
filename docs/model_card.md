# Hindsight — Model Card

## 1. Model overview

Hindsight is a research project investigating whether including follow-up X-rays in training and changing how training images are sampled can improve pediatric wrist fracture detection on initial examinations. It was developed as part of ENG2440 — Medical Imaging and AI in Healthcare at Mohamed bin Zayed University of Artificial Intelligence (MBZUAI).

This card covers all 18 trained YOLOv8s models, rather than a single selected model. Six training configurations are evaluated using three independent training seeds (17, 29 and 43).

| Experiment | Training images | Sampling strategy |
|---|---|---|
| A (baseline) | Initial examinations only | Image-uniform |
| B | Initial examinations only | Patient-uniform |
| C | Initial + eligible non-cast-tagged follow-ups | Image-uniform |
| D | Initial + eligible non-cast-tagged follow-ups | Patient-uniform |
| E | Initial + all eligible follow-ups | Image-uniform |
| F | Initial + all eligible follow-ups | Patient-uniform |

Image-uniform sampling gives every training image an equal chance of selection. Patient-uniform sampling first selects a patient with equal probability, then selects one of that patient's images with equal probability.

## 2. Intended use

The models are intended for academic research on pediatric wrist fracture detection, including comparisons of training dataset composition, sampling methods, detection errors, subgroup performance and generalization to independent datasets.

The models take a wrist X-ray as input and return predicted fracture bounding boxes with confidence scores. They identify potential fracture locations rather than providing a complete clinical diagnosis.

**The models are not intended for clinical use.** They should not be used to rule out fractures, recommend treatment, prioritize patients or replace a qualified clinician's assessment. They have not been clinically validated, and their performance on the independent external dataset is poor. Performance on other anatomical regions, imaging modalities and patient populations has not been established by the retained wrist-focused evaluation.

## 3. Data and training

### Internal dataset: GRAZPEDWRI-DX

After eligibility screening, 13,880 images from 4,713 patients are retained, including 10,350 initial examination images and 3,530 eligible follow-up images. Follow-up eligibility is inferred from study ordering and available metadata, rather than confirmed injury histories.

The dataset is split by patient using seed 42. No patient is shared between training, validation and testing. Validation and internal testing contain only initial examination images.

| Split | Patients | Initial examination images |
|---|---:|---:|
| Training | 3,299 | 7,273 |
| Validation | 707 | 1,543 |
| Test | 707 | 1,534 |

The three training datasets contain 7,273, 8,199 and 9,737 images, respectively, depending on the inclusion of follow-up images. The same training patients and initial images are retained across configurations.

Original 16-bit images are converted to 8-bit images by clipping intensities to the 1st and 99th percentiles and scaling them to 0–255. Annotations are converted to YOLO bounding box format without changing image dimensions.

### Training settings

All models start from the same COCO-pretrained YOLOv8s weights and use the same training settings and augmentation policy. Each model is trained for 50 epochs with 8,000 image samples per epoch, using sampling with replacement, a batch size of 32 and an input size of 1024 × 1024 pixels. The optimizer is AdamW with an initial learning rate of 0.001 and weight decay of 0.0005.

For each run, the checkpoint with the highest internal validation mAP50-95 is selected. The detection confidence threshold is chosen separately for each model by maximizing F1 on the internal validation set. That threshold is kept unchanged during internal and external testing.

## 4. Evaluation and performance

The models are evaluated on the internal test set and a fixed subset of 783 wrist X-rays from FracAtlas, containing 207 images with annotated fractures and 254 fracture bounding boxes. The external models are not retrained or fine-tuned. The same evaluation settings and validation-selected confidence thresholds are used on both datasets.

A further exploratory evaluation applies a uniform 180-degree rotation to the same external images and their annotations. No model weights or confidence thresholds are changed.

Precision, recall and F1 are measured using one-to-one matching at intersection over union (IoU) of at least 0.5 and the selected confidence threshold. Average precision is measured using the standard Ultralytics evaluation procedure, with a minimum prediction confidence of 0.001. The following tables report mean scores across the three seeds of each experiment, expressed as percentages. Full results, including standard deviations, are available in the [experiment log](experiment_log.md).

### Internal test performance

| Experiment | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| A | 93.97 | 84.38 | 88.88 | 93.20 | 55.68 |
| B | 93.29 | 83.08 | 87.85 | 91.98 | 54.52 |
| C | 94.12 | 84.42 | 88.98 | 93.12 | 54.93 |
| D | 93.98 | 84.15 | 88.79 | 93.02 | 55.48 |
| E | 94.23 | 85.26 | 89.51 | 93.38 | 55.74 |
| F | 93.18 | 86.09 | 89.49 | 93.41 | 55.97 |

Including all eligible follow-up images produces the strongest overall internal results. Experiment E has the highest mean precision and F1, while F has the highest mean recall and both mAP scores. Patient-uniform sampling does not consistently improve performance across training datasets.

### External performance and orientation sensitivity

| Experiment | Original recall | Original F1 | Original mAP50 | Rotated recall | Rotated F1 | Rotated mAP50 |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.66 | 1.23 | 0.88 | 7.61 | 11.71 | 6.77 |
| B | 0.13 | 0.20 | 0.33 | 4.20 | 5.80 | 3.23 |
| C | 0.52 | 1.04 | 1.19 | 2.76 | 4.93 | 4.21 |
| D | 0.39 | 0.72 | 0.41 | 5.25 | 8.18 | 5.37 |
| E | 0.66 | 1.28 | 1.32 | 3.28 | 6.13 | 10.04 |
| F | 0.66 | 1.28 | 2.54 | 6.04 | 10.19 | 12.52 |

All six configurations miss the vast majority of annotated fractures on the original external dataset. For example, F has mean internal recall of 86.09% but external recall of only 0.66%. High external precision in some configurations should not be interpreted as strong performance because very few predictions are accepted at the selected thresholds.

Rotation improves recall, F1, mAP50 and mAP50-95 for all 18 models, but external detection remains poor. The results indicate sensitivity to image orientation; they do not establish that orientation is the sole cause of the performance difference. Rotation is an exploratory investigation using the same external subset, not an independently validated correction for clinical images.

## 5. Performance differences and common errors

The internal test analysis identifies differences across patient and image characteristics:

| Characteristic | Observed finding |
|---|---|
| Age | Recall and F1 are lower among older patients. |
| Gender | Recall and F1 are lower among male patients. |
| Image projection | Lateral images have lower recall and F1 than frontal images. |
| Fracture bounding box size | Smaller annotated fracture regions are more difficult to detect. |

These findings are observed across configurations, but their causes are not established. Differences in age distribution may partly explain the observed gender difference. Only seven oblique images are present in the internal test set, so they are excluded from the projection comparison. The subgroup results should not be interpreted as proof of equal or unequal clinical safety across patient populations.

Approximately 80–82% of internal false negatives are associated with predictions that sufficiently overlap an annotated fracture but fall below the selected confidence threshold. Localization errors and unrelated predictions together account for approximately 78–92% of false positives. Missed fractures could delay appropriate care, while false-positive predictions could lead to unnecessary assessment if the model were used clinically. These potential consequences were not measured in a clinical study.

## 6. Confidence and calibration

Expected Calibration Error (ECE) measures the agreement between predicted confidence and observed correctness. It is calculated from saved predicted boxes with confidence scores of at least 0.001, using 10 equal-width confidence intervals and one-to-one matching at IoU of at least 0.5. ECE is calculated separately for each model; the table reports mean ± standard deviation across the three seeds, in percent.

| Experiment | Internal test ECE | Original FracAtlas ECE | Rotated FracAtlas ECE |
|---|---:|---:|---:|
| A | 3.80 ± 0.41 | 2.10 ± 0.80 | 3.09 ± 0.83 |
| B | 3.70 ± 1.63 | 2.04 ± 1.44 | 3.49 ± 1.71 |
| C | 5.66 ± 0.26 | 2.28 ± 0.63 | 2.73 ± 0.51 |
| D | 3.14 ± 0.70 | 1.40 ± 0.44 | 1.88 ± 0.62 |
| E | 4.02 ± 1.96 | 2.41 ± 1.07 | 4.69 ± 2.95 |
| F | 4.55 ± 0.10 | 2.97 ± 1.27 | 3.59 ± 2.15 |

The original external dataset has lower mean ECE in all six experiments despite substantially worse detection performance. When predictions from all 18 models are combined for each dataset, 94.35% of original external predictions have confidence of 10% or less, compared with 78.81% of internal test predictions. Both datasets have similarly small calibration gaps in that interval (0.56 and 0.58 percentage points, respectively). The remaining intervals, where larger gaps are observed, contain fewer external predictions. This helps explain the lower external ECE but is not an exact breakdown of the ECE calculated separately for each model.

Reliability diagrams show that predictions on the internal test dataset are generally underconfident at higher confidence levels, while predictions on the original external dataset are generally overconfident at higher confidence levels. After rotation, detection improves but mean ECE increases in all six experiments. Confidence scores and calibration must therefore be interpreted alongside detection performance. This calibration analysis does not directly measure fractures that receive no matching prediction.

## 7. Limitations and responsible use

- The study uses three training seeds per configuration and does not establish statistical significance through formal tests.
- Follow-up images are selected using available metadata, not confirmed injury continuity.
- The external evaluation uses one manually selected wrist subset. Generalization to other datasets and clinical settings remains unestablished.
- The exploratory rotation experiment was designed after observing external results. It uses a uniform rotation rather than correcting each image's anatomical orientation and has not been independently validated. The original external results remain the primary external evaluation.
- Differences in image intensity, anatomical coverage and patient populations may contribute to external failure, but their effects have not been isolated.
- Confidence scores are not validated probabilities of a patient having a fracture. No clinical operating threshold, patient outcomes or prospective clinical benefit has been established.

Before any clinical use could be considered, the models would require further development, independent evaluation on diverse and representative pediatric wrist datasets, assessment of subgroup performance, clinically justified operating thresholds and prospective clinical validation. The current results do not support deployment.

## 8. Reproducibility and availability

The repository includes the training and evaluation scripts, training configurations and histories, saved evaluation results, and analysis notebook. Training uses fixed random seeds and deterministic settings, but identical results are not guaranteed across different hardware and software environments.

The trained weights and original datasets are excluded from Git. Each selected checkpoint is stored locally at `checkpoints/<experiment>_seed<seed>/weights/best.pt`. Users without the checkpoints must retrain the models to reproduce inference; the saved evaluation results support analysis without retraining.

Supporting documentation:

- [README and reproduction instructions](../README.md)
- [Experiment log](experiment_log.md)
- [Eligibility rules](eligibility_rules.md)
- [Patient splitting rules](splitting_rules.md)
- [Analysis notebook](../notebooks/hindsight.ipynb)

Dataset and pretrained model references are provided in the README. The use and redistribution of those resources remain subject to their respective terms.
