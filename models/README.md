# RetinaAI Model Registry

This directory contains the trained model checkpoint required
by the RetinaAI inference engine.

## Production Model

| Configuration              | Value                 |
| -------------------------- | --------------------- |
| Architecture               | U-Net                 |
| Encoder                    | MobileNetV2           |
| Encoder Depth              | 5                     |
| Training Initialization    | ImageNet              |
| Decoder Channels           | (128, 64, 32, 16, 16) |
| Input Channels             | 3                     |
| Output Channels            | 2                     |
| Input Resolution           | 512 x 512             |
| Activation                 | None (Logits)         |
| Parameters                 | 4,135,202             |
| Best Checkpoint Epoch      | 40                    |
| Checkpoint Size            | 16.04 MiB             |
| Segmentation Threshold     | 0.5                   |
| Experimental CDR Threshold | 0.69                  |

The two output channels represent the optic disc and optic cup
segmentation masks.

Sigmoid activation is applied during inference.

## Required Checkpoint

Place the trained production checkpoint at:

```text
models/mobilenetv2_unet.pth
```

Model weights are excluded from Git history.

The checkpoint is currently maintained in the project's
private research storage.

## Research Model Registry

| Architecture      | Parameters |      Size | Role       |
| ----------------- | ---------: | --------: | ---------- |
| Vanilla U-Net     |      7.76M | 29.68 MiB | Baseline   |
| MobileNetV2 U-Net |      4.14M | 16.04 MiB | Production |
| ResNet34 U-Net    |     22.57M | 86.26 MiB | Research   |
| Attention U-Net   |      7.85M | 30.02 MiB | Research   |

All four trained architectures are retained for comparative
research and reproducibility.

Only MobileNetV2 U-Net is required to run the current
application.

## Model Distribution

Public checkpoint distribution is pending a review of
applicable dataset and model licensing requirements.

Future versions may distribute approved checkpoints through
GitHub Releases or a dedicated model repository.
