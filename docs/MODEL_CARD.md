# Model card — RetinaAI segmentation model family

**Author:** Mayuresh Joshi  
**Status:** V2 development; research and educational use only.  
**Task:** Two-channel optic disc and optic cup segmentation from retinal color fundus photographs.

## Checkpoints

| Architecture | Encoder / design | Parameters | Frozen checkpoint epoch | Size (MiB) |
|---|---|---:|---:|---:|
| Vanilla U-Net | Custom convolutional encoder-decoder | 7,763,074 | 88 | 29.68 |
| MobileNetV2 U-Net | ImageNet-initialized MobileNetV2 encoder | 4,135,202 | 40 | 16.04 |
| ResNet34 U-Net | ImageNet-initialized ResNet34 encoder | 22,569,314 | 27 | 86.26 |
| Attention U-Net | Custom U-Net with attention-gated skip connections | 7,850,838 | 76 | 30.02 |

The two custom models use encoder features (32, 64, 128, 256). The SMP models use encoder depth 5, decoder channels (128, 64, 32, 16, 16), three input channels, two output classes and no final activation. Segmentation Models PyTorch version 0.5.0 was recorded in their checkpoints. Pretrained encoder weights are not downloaded during frozen inference.

## Training configuration recorded in the notebook

- Dataset: Drishti-GS; 40 training, 10 validation, 51 held-out test images.
- Input resolution: 512 × 512; RGB; OD and OC are two independent binary masks.
- Seed: 42; batch size: 4.
- Loss: equal-weight BCEWithLogits and soft Dice loss.
- Optimizer: AdamW; learning rate 1e-4; weight decay 1e-4.
- Scheduler: ReduceLROnPlateau monitoring validation mean Dice, factor 0.5, patience 5, minimum learning rate 1e-7.
- Up to 100 epochs; early stopping patience 15; best checkpoint chosen by validation mean Dice.
- Mixed precision on CUDA. Horizontal flip, rotation, and brightness/contrast augmentation on training images only.

These are documented notebook settings rather than a guarantee of bitwise reproducible training.

## Recorded held-out results (51 images)

| Model | OD Dice | OC Dice | Mean Dice | vCDR MAE |
|---|---:|---:|---:|---:|
| Vanilla U-Net | 95.72% | 86.47% | 91.09% | 0.06619 |
| MobileNetV2 U-Net | 96.79% | 89.57% | 93.18% | 0.04743 |
| ResNet34 U-Net | 95.95% | 88.93% | 92.44% | 0.06999 |
| Attention U-Net | 95.84% | 87.00% | 91.42% | 0.05899 |

MobileNetV2 remains the default because it has the highest recorded mean Dice, lowest vCDR MAE and smallest model size in this experiment. The other models are selectable research alternatives.

All four frozen hashes, checkpoint epochs and saved aggregate metrics were verified locally on 20 December 2026. An Attention U-Net validation reporting error was corrected in separate audited copies. This did not change the held-out aggregate metrics. See [EXPERIMENTAL_RESULTS.md](EXPERIMENTAL_RESULTS.md) for the correction details and evidence limitations.

## Intended use and non-intended use

Research experimentation, education and comparison on authorized de-identified retinal images. Not intended for diagnosis, treatment decisions, independent clinical screening or identifying patients. The historical MobileNetV2 vCDR threshold is experimental metadata and is not a clinical cutoff. The V2 dashboard deliberately omits diagnostic labels.

## Limitations and risks

- Small sample size, evaluation restricted to one dataset, no external or prospective clinical validation.
- Image quality, camera characteristics, abnormal anatomy and localization errors may affect performance.
- Anatomical containment guarantees a mask constraint only; it does not guarantee an accurate boundary.
- A successful calculation or high dataset-level Dice does not imply individual-image confidence.
- Current software verification includes one local demo image and synthetic tests, not a full deployed-pipeline reevaluation.

## Asset availability

The exact trained checkpoints are intentionally not bundled. Use authorized copies matching the frozen hashes in the configuration. Redistribution rights and licensing remain under review. No permission to redistribute data or weights is implied by this model card.
