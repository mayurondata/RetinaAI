# Experimental results and audit trail

**Evidence scope:** Historical notebook experiments on Drishti-GS. On 20 December 2026, aggregate validation, ablation and held-out results were checked against saved individual records and frozen checkpoints. This audit recomputed summaries; it did not rerun segmentation or establish clinical accuracy.

## Held-out evaluation (51 images per architecture)

| Model | OD Dice | OC Dice | Mean Dice | vCDR MAE | vCDR RMSE |
|---|---:|---:|---:|---:|---:|
| Vanilla U-Net | 0.957171 | 0.864715 | 0.910943 | 0.066190 | 0.098674 |
| MobileNetV2 U-Net | 0.967908 | 0.895695 | 0.931802 | 0.047431 | 0.060913 |
| ResNet34 U-Net | 0.959547 | 0.889291 | 0.924419 | 0.069989 | 0.082152 |
| Attention U-Net | 0.958424 | 0.870018 | 0.914221 | 0.058986 | 0.085390 |

All four historical models recorded 51 valid CDR estimates, zero empty predictions, zero incomplete-localization flags, and zero postprocessing anatomical violations. These are checks against the recorded masks, not proof of model accuracy on new inputs.

Dice is 2 × intersection divided by the sum of predicted and reference foreground areas; the experiment uses a small smoothing term. IoU is intersection divided by union. Mean Dice averages OD and OC, with image-level metrics averaged across the partition. vCDR MAE averages absolute predicted-minus-reference CDR errors; RMSE is the root mean squared error; bias is the mean signed error. The historical cup-area error is a signed relative area percentage, not absolute percentage error.

## Validation ablation (10 images)

| Model | Raw mean Dice | Corrected mean Dice | Raw vCDR MAE | Corrected vCDR MAE |
|---|---:|---:|---:|---:|
| Vanilla U-Net | 0.910909 | 0.913832 | 0.163125 | 0.076789 |
| MobileNetV2 U-Net | 0.937747 | 0.937749 | 0.036439 | 0.036439 |
| ResNet34 U-Net | 0.920075 | 0.920127 | 0.064384 | 0.064384 |
| Attention U-Net | 0.913970 | 0.916047 | 0.145350 | 0.064943 |

The ablation compared raw masks, largest connected components, and largest connected components plus anatomical containment. The latter configuration is used above. The raw vCDR MAE fell by about 52.9% for Vanilla U-Net and 55.3% for Attention U-Net on the validation partition.

## Historical CPU benchmark

| Model | Parameters | Size (MiB) | Mean model latency (ms) |
|---|---:|---:|---:|
| Vanilla U-Net | 7,763,074 | 29.68 | 1615.42 |
| MobileNetV2 U-Net | 4,135,202 | 16.04 | 298.89 |
| ResNet34 U-Net | 22,569,314 | 86.26 | 669.52 |
| Attention U-Net | 7,850,838 | 30.02 | 1674.95 |

Thirty CPU model runs per architecture, with two CPU threads. This is historical model-only latency, not whole-application latency. The hardware record is incomplete and the benchmark was not rerun by the audit.

## Historical classification experiment

The notebook explored a MobileNetV2 vCDR-only classifier using a threshold selected on 10 validation images, then evaluated on the held-out split. At the selected threshold of 0.69 it recorded 78.43% accuracy, 86.84% sensitivity, 53.85% specificity, 70.34% balanced accuracy, 84.62% precision, 85.71% F1 and ROC-AUC 0.8704. The threshold has no established clinical validity; the deployed dashboard omits diagnostic classification.

## Attention U-Net reporting correction

The original baseline summary incorrectly recorded epoch 27 and validation metrics matching ResNet34. The notebook's training-history and checkpoint output identified epoch 76; the separate raw validation and ablation records were inconsistent with the stale baseline. Reused notebook state is the likely cause, not a demonstrated training failure.

| Field | Historical erroneous baseline | Verified or recomputed value |
|---|---:|---:|
| Checkpoint epoch | 27 | 76 |
| OD Dice | 0.964269 | approximately 0.966329 |
| OC Dice | 0.875880 | approximately 0.861610 |
| Mean Dice | 0.920075 | approximately 0.913970 |
| vCDR MAE | 0.064384 | approximately 0.145350 |

The local audit script recomputed baseline metrics from saved validation records, checked all three ablation methods, compared saved results from 204 held-out model-image pairs, verified all checkpoint hashes and verified actual checkpoint epochs against the training histories. Eleven Attention U-Net baseline fields required correction; zero fields required correction for the other three models (within the script's numeric tolerance). The four held-out test summaries matched.

The original CSVs and checkpoints were preserved. The local generated directory `research/audited/` contains corrected aggregate baselines and comparison tables, a verified held-out summary, and an audit report with relative source paths and file hashes. Historical latency values were retained. These outputs are not automatically published.

## Remaining evidence gaps

The audit matches aggregates and checkpoint identity but does not independently prove that every stored prediction was produced by the frozen checkpoint or that the deployed implementation reproduces those results. A new full held-out evaluation of the application pipeline, external validation, and fully documented hardware benchmarking remain future work.

Related: [MODEL_CARD.md](MODEL_CARD.md), [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
