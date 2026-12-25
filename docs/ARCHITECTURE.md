# RetinaAI architecture

RetinaAI is a research software prototype for segmentation of the optic disc (OD) and optic cup (OC) in retinal fundus photographs. V2 integrates four model architectures behind a shared inference engine and a Streamlit user interface.

## Runtime components

| Component | Responsibility |
|---|---|
| `app.py` | User-selected demo or authorized upload, single-model and comparison modes, visualization, research downloads |
| `retinaai/quality_checks.py` | Image decoding and structural validation |
| `retinaai/model_loader.py` | Model registry, checkpoint discovery, verification, architecture construction and analyzer factory |
| `retinaai/architectures.py` | Original custom Vanilla U-Net and Attention U-Net definitions |
| `retinaai/core.py` | Localization, preprocessing, prediction, anatomical cleanup, coordinate restoration and measurements |
| `retinaai/settings.json` | Frozen research settings and checkpoint integrity metadata |
| `tests/` | Automated checks of individual components and the integration pipeline |

```mermaid
flowchart TD
    A[Authorized fundus image] --> B[Decode and validate]
    B --> C[Localize optic nerve head]
    C --> D[Crop, pad, enhance and resize]
    D --> E[RGB normalization]
    F[Model registry and frozen checkpoint] --> G[Selected segmentation model]
    E --> G
    G --> H[OD and OC logits]
    H --> I[Sigmoid and binary threshold]
    I --> J[Connected-component cleanup and cup containment]
    J --> K[Restore original coordinates]
    K --> L[Measurements and overlays]
    L --> M[Dashboard and research downloads]
```

## Image preprocessing

The frozen research procedure localizes the optic nerve head using a brightness-and-shape heuristic, not a separate learned detector. It examines the central 70% of the image, thresholds nonzero grayscale intensities at the 99th percentile, removes noise with morphological opening, scores candidate contours using area, circularity and centrality, and falls back to the brightest valid pixel when no contour is selected.

The estimated center defines a 700 × 700 pixel ROI. Padding preserves the requested crop geometry near image boundaries. CLAHE enhances the LAB luminance channel (clip limit 2.0, tile grid 8 × 8). The ROI is resized to 512 × 512, converted from BGR to RGB and normalized with ImageNet mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225), after scaling by 255. The model receives a float tensor of shape (1, 3, 512, 512).

This description is grounded in the frozen notebook pipeline. A held-out rerun of the actual deployed implementation is still needed to quantify any behavior differences.

## Model inference and postprocessing

The output is a (1, 2, 512, 512) logit tensor. Channel 0 represents OD, channel 1 represents OC. Since the anatomical regions overlap, they are independent binary predictions, not mutually exclusive softmax classes.

1. Apply sigmoid to logits and threshold probabilities at 0.5.
2. Retain the largest connected components.
3. Enforce OC containment within OD.
4. Detect empty masks and potential ROI-boundary truncation.
5. Restore masks to the original image geometry using nearest-neighbor resizing and crop metadata.
6. Generate overlays, warnings and available measurements.

The threshold of 0.5 is a segmentation threshold, not the historical vCDR classification threshold.

## Anatomical measurements

For nonempty foreground masks, let h and w denote the inclusive bounding-box height and width in pixels and A the number of foreground pixels.

- Vertical CDR = h(OC) / h(OD).
- Horizontal CDR = w(OC) / w(OD).
- Area ratio = A(OC) / A(OD).

These bounding-box-based estimates are not clinical measurements. The system withholds invalid measurements and exposes warnings; successful processing does not establish accurate segmentation.

## Dashboard behavior

Single-model mode selects one available checkpoint. Comparison mode requires two or more and runs them sequentially on the same input image. Green contours indicate OD and red contours indicate OC. Model resources are cached separately from input images; outputs are invalidated when the input or model selection changes. The UI does not assign glaucoma diagnoses.

Streamlit and [FastAPI](API.md) are independent entry points to the same local CPU engine. Streamlit displays masks and overlays. The API returns JSON measurements. Each process maintains its own model cache. Neither service requires the other to be running.

Related: [MODEL_CARD.md](MODEL_CARD.md), [DATASET.md](DATASET.md), [TESTING.md](TESTING.md).
