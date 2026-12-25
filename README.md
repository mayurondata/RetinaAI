# RetinaAI · Retinal fundus segmentation

[![RetinaAI CI](https://github.com/mayurondata/RetinaAI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mayurondata/RetinaAI/actions/workflows/ci.yml)
[![API checks](https://github.com/mayurondata/RetinaAI/actions/workflows/retina-api.yml/badge.svg?branch=main)](https://github.com/mayurondata/RetinaAI/actions/workflows/retina-api.yml)

[Release v2.0.0](https://github.com/mayurondata/RetinaAI/releases/tag/v2.0.0) · [Results](#results) · [Installation](#installation) · [API](#local-inference-api) · [Documentation](#technical-documentation)

RetinaAI segments the **optic disc** and **optic cup** in a retinal fundus photograph. Inspect the predicted boundaries in Streamlit, compare four U-Net models on the same image, or request measurements from a local FastAPI service.

> **Research and education only.** RetinaAI has not been clinically validated. It cannot diagnose or rule out glaucoma.

## Dashboard

![MobileNetV2 U-Net results showing the full retina, a close-up of the optic nerve head and measurement cards](docs/images/single-model.webp)

Green outlines the predicted disc and red outlines the cup. On this image, MobileNetV2 U-Net estimated a vertical cup-to-disc ratio (CDR) of **0.7312** and a horizontal CDR of **0.7594**.

<details>
<summary>Compare four models on the same image</summary>

![Comparison table for all four models with the first two overlays fully visible](docs/images/comparison.webp)

The vertical CDR ranges from 0.6393 to 0.7312. The differences show how much the predictions vary. Determining which contour is closest to the reference requires expert annotations.

</details>

<details>
<summary>Choose a model and preview the input</summary>

![Streamlit sidebar with MobileNetV2 U-Net selected and the fundus image ready for analysis](docs/images/input.webp)

</details>

## Results

In the recorded **51-image Drishti-GS test set**, MobileNetV2 U-Net had the highest mean Dice and the lowest vertical CDR error. It was also the smallest model at 4.14 million parameters (16.04 MiB).

![Recorded model comparison showing mean Dice and vertical CDR error for four U-Net architectures](docs/images/benchmark.svg)

<details>
<summary>Disc and cup scores, dataset split and audit details</summary>

Historical results from the 51-image Drishti-GS test partition:

| Architecture | OD Dice | OC Dice | Mean Dice | vCDR MAE |
|---|---:|---:|---:|---:|
| Vanilla U-Net | 95.72% | 86.47% | 91.09% | 0.0662 |
| **MobileNetV2 U-Net** | **96.79%** | **89.57%** | **93.18%** | **0.0474** |
| ResNet34 U-Net | 95.95% | 88.93% | 92.44% | 0.0700 |
| Attention U-Net | 95.84% | 87.00% | 91.42% | 0.0590 |

MobileNetV2 U-Net also recorded a vCDR RMSE of 0.0609, valid CDR estimates on 51/51 test images, and zero anatomical containment violations after postprocessing.

Dice measures mask overlap with the annotated reference. vCDR MAE measures absolute error in vertical CDR estimation. These are dataset-level results, not confidence scores for individual uploaded images.

**Evidence boundary:** These metrics are historical research results, not a fresh evaluation by the V2 application or CI. On 20 December 2026, all four frozen checkpoint hashes and epochs, saved validation/ablation summaries and held-out aggregates were checked. An Attention U-Net baseline reporting error (epoch 27 instead of 76, with stale metrics) was corrected in separate audited copies; the original records were preserved and all four held-out summaries matched. This audit reaggregated saved records, not new predictions. A complete held-out reevaluation of the deployed pipeline, external validation and clinical validation remain outstanding. See [Experimental results and audit trail](docs/EXPERIMENTAL_RESULTS.md).

## Dataset and experimental design

The research models were developed using Drishti-GS, a retinal image dataset with expert annotations for optic nerve head segmentation.

| Partition | Images |
|---|---:|
| Training | 40 |
| Validation | 10 |
| Held-out test | 51 |
| Total | 101 |

The original 50-image training partition was divided into 40 training and 10 validation images. The separate 51-image test partition contains 38 glaucoma-labeled and 13 normal-labeled images. Ground-truth annotations were used for supervised OD and OC segmentation.

Dataset reference: Sivaswamy et al., [Drishti-GS: Retinal image dataset for optic nerve head (ONH) segmentation](https://doi.org/10.1109/ISBI.2014.6867807), IEEE ISBI 2014.

</details>

## Using RetinaAI

- **Single model** — Select a checkpoint and inspect the original image, binary masks and segmentation overlays. Export masks, the overlay and JSON measurements.
- **Compare models** — Select two to four architectures. Switch all panels between close-ups, full images and masks. Export the comparison as CSV, JSON or ZIP.
- **Local API** — Request measurements from Python or another client. Streamlit and FastAPI use the same inference engine and run independently.

**Before you start**, you need an authorized frozen checkpoint for each model you run. The repository excludes the weights, original dataset and standalone demo image. You can run the core unit tests without those files.

## Installation

Python 3.13 was used for the verified Windows CPU environment and the CI workflow. Compatible CPU builds of PyTorch and torchvision are required.

### 1. Clone and create a virtual environment

```bash
git clone -b main https://github.com/mayurondata/RetinaAI.git
cd RetinaAI
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS shell:

```bash
source .venv/bin/activate
```

### 2. Install dependencies

For the Windows/Linux CPU setup, use the official CPU wheel index for the PyTorch requirements. Other platforms may need an appropriate platform-specific installation.

```bash
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu -r requirements-torch.txt
python -m pip install -r requirements.txt
python -m pip check
```

### 3. Prepare authorized model assets

The trained checkpoints are intentionally not distributed through this repository. To run all four models, obtain authorized copies of the exact frozen checkpoints and place them as follows:

```text
models/vanilla_unet.pth
models/mobilenetv2_unet.pth
models/resnet34_unet.pth
models/attention_unet.pth
```

The optional authorized demo image is placed at `assets/demo_fundus.png`. If it is absent, use the upload mode with an authorized, de-identified research image.

An available compatible checkpoint is needed for actual model inference; compare mode requires at least two. Arbitrary weights are not accepted as substitutes for the frozen checkpoints. The code and its asset-independent tests can be inspected without these files.

### 4. Launch the application

```bash
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually http://localhost:8501.

Select single-model or comparison mode, choose the architecture(s), select a demo or authorized upload, run inference and inspect the masks, overlays and measurements. Download the research outputs if required. Use only images that you have permission to process; do not upload identifiable patient images. Local execution is not a claim of regulatory compliance.

## Local inference API

The dashboard and FastAPI independently use the same CPU inference engine. After installing the application dependencies and providing the authorized checkpoints, run the following from the repository root.

```bash
python -m pip install -r requirements-api.txt
python -m pip check
python -m uvicorn retina_api:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs) to try the API. Use GET /health for liveness, GET /models for checkpoint availability, POST /predict for one model, and POST /compare for two to four models. See the [API guide](docs/API.md) for request examples and upload restrictions. Keep this service local and use only authorized, de-identified research images.

## How inference works

```mermaid
flowchart TD
    A[Authorized retinal fundus image] --> B[Image decoding and validation]
    B --> C[ONH localization and ROI extraction]
    C --> D[CLAHE and frozen normalization]
    D --> E[Selected segmentation model]
    E --> F[OD and OC probability maps]
    F --> G[Thresholding and anatomical postprocessing]
    G --> H[CDR and area ratio estimation]
    G --> I[Mask restoration to original coordinates]
    H --> J[Streamlit dashboard and export]
    I --> J
```

The comparison mode runs selected models sequentially on the same fundus image and displays their results together. The preprocessing and postprocessing pipeline is shared across architectures. Outputs that fail the segmentation checks are marked for review rather than assigned misleading measurements.

The models use RGB inputs at 512 × 512 pixels, ImageNet normalization and two independent output channels (OD and OC). The segmentation probability threshold is 0.5, distinct from any experimental CDR threshold. Postprocessing retains the largest connected components and enforces cup containment within the optic disc. The shared pipeline restores the masks to the original image coordinates.

<details>
<summary>Model sizes, checkpoint epochs and CPU benchmark</summary>

## Model library

All four architectures are integrated into the application. The model loader reconstructs the original architecture and verifies the checkpoint against its frozen SHA-256 digest, metadata, expected parameter count and state dictionary.

| Architecture | Parameters | Checkpoint size | Checkpoint epoch |
|---|---:|---:|---:|
| Vanilla U-Net | 7,763,074 | 29.68 MiB | 88 |
| **MobileNetV2 U-Net** | **4,135,202** | **16.04 MiB** | 40 |
| ResNet34 U-Net | 22,569,314 | 86.26 MiB | 27 |
| Attention U-Net | 7,850,838 | 30.02 MiB | 76 |

MobileNetV2 U-Net is the preferred default because of its recorded segmentation performance and computational efficiency. The other three architectures are available for comparative research, not merely offline benchmarks.

## Recorded held-out test-set performance

Historical results from the 51-image Drishti-GS test partition:

| Architecture | OD Dice | OC Dice | Mean Dice | vCDR MAE |
|---|---:|---:|---:|---:|
| Vanilla U-Net | 95.72% | 86.47% | 91.09% | 0.0662 |
| **MobileNetV2 U-Net** | **96.79%** | **89.57%** | **93.18%** | **0.0474** |
| ResNet34 U-Net | 95.95% | 88.93% | 92.44% | 0.0700 |
| Attention U-Net | 95.84% | 87.00% | 91.42% | 0.0590 |

MobileNetV2 U-Net also recorded a vCDR RMSE of 0.0609, valid CDR estimates on 51/51 test images, and zero anatomical containment violations after postprocessing.

Dice measures mask overlap with the annotated reference. vCDR MAE measures absolute error in vertical CDR estimation. These are dataset-level results, not confidence scores for individual uploaded images.

**Evidence boundary:** These metrics are historical research results, not a fresh evaluation by the V2 application or CI. On 20 December 2026, all four frozen checkpoint hashes and epochs, saved validation/ablation summaries and held-out aggregates were checked. An Attention U-Net baseline reporting error (epoch 27 instead of 76, with stale metrics) was corrected in separate audited copies; the original records were preserved and all four held-out summaries matched. This audit reaggregated saved records, not new predictions. A complete held-out reevaluation of the deployed pipeline, external validation and clinical validation remain outstanding. See [Experimental results and audit trail](docs/EXPERIMENTAL_RESULTS.md).

## Recorded computational efficiency

| Architecture | Mean CPU model inference latency |
|---|---:|
| Vanilla U-Net | 1615.42 ms |
| MobileNetV2 U-Net | **298.89 ms** |
| ResNet34 U-Net | 669.52 ms |
| Attention U-Net | 1674.95 ms |

In the original benchmark (30 runs per architecture, two CPU threads), MobileNetV2 U-Net used approximately 46.73% fewer parameters, a 45.95% smaller checkpoint and achieved approximately 5.40× faster model inference than Vanilla U-Net.

These were model-only latencies, not end-to-end application times. Hardware and environment differences affect performance; a fully specified deployment benchmark remains to be documented.

</details>

<details>
<summary>Postprocessing study and historical classification experiment</summary>

## Anatomical postprocessing

The historical Vanilla U-Net validation ablation compared raw predictions against anatomically corrected predictions.

| Metric | Raw prediction | Corrected prediction |
|---|---:|---:|
| OD Dice | 0.9622 | 0.9667 |
| OC Dice | 0.8596 | 0.8610 |
| Mean Dice | 0.9109 | 0.9138 |
| vCDR MAE | 0.1631 | 0.0768 |
| vCDR RMSE | 0.2240 | 0.0873 |
| Anatomical violations | 2 | 0 |

The recorded vCDR MAE reduction was approximately 52.9% on that validation partition. This does not demonstrate generalization to other datasets.

## Historical CDR-based classification experiment

An exploratory MobileNetV2 vCDR threshold of 0.69 was selected on the 10-image validation partition and evaluated on the 51-image held-out test partition.

| Metric | Recorded result |
|---|---:|
| Accuracy | 78.43% |
| Sensitivity | 86.84% |
| Specificity | 53.85% |
| Balanced accuracy | 70.34% |
| Precision | 84.62% |
| F1 score | 85.71% |
| ROC-AUC | 0.8704 |

The threshold is retained as experimental MobileNetV2 metadata. It is not a clinically validated cutoff and is not transferred to the other models. The V2 dashboard emphasizes anatomical measurements and does not display diagnostic glaucoma labels or threshold-based diagnostic flags.

</details>

## Testing and continuous integration

Install the development requirements alongside the application dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Run the tests that do not require private research assets, as used in GitHub Actions:

```bash
python -m pytest -v -m "not integration"
```

Run real-checkpoint integration tests once the authorized frozen checkpoints and demo image are present:

```bash
python -m pytest -v -m integration
```

Run the entire suite:

```bash
python -m pytest -v
```

| Verification at the documented development milestone | Result |
|---|---|
| Unit and synthetic inference tests | 52 passed |
| Local real-checkpoint integration tests | 4 passed |
| Local pytest suite | 56 passed |
| Core and API workflows on `main` | Passed at `7349fee` |
| Four-model checkpoint verification | 4/4 passed |
| Real fundus image inference | 4/4 passed |

The local integration tests require non-distributed assets, and may skip when unavailable. The GitHub Actions workflow runs the asset-independent tests rather than publishing those assets.

Optional checkpoint and inference inspection scripts (run with the applicable local assets):

```bash
python inspect_checkpoints.py
python verify_models.py
python test_model_loader.py
python test_real_inference.py
```

These checks cover software behavior and model compatibility; passing tests does not validate segmentation quality or clinical usefulness.

### API verification

Install the API dependencies above, then run the following separately from pytest.

```bash
python -m unittest discover -s api_checks -v
python check_api_local.py
```

The first command runs 10 controlled endpoint checks. The second needs all four frozen checkpoints and the authorized demo image. It compares 12 API measurements with direct inference. A separate GitHub Actions workflow runs the controlled endpoint checks.

## Technical documentation

- [API endpoints and examples](docs/API.md)
- [System architecture](docs/ARCHITECTURE.md)
- [Model card](docs/MODEL_CARD.md)
- [Dataset and preprocessing](docs/DATASET.md)
- [Experimental results and audit trail](docs/EXPERIMENTAL_RESULTS.md)
- [Reproducibility guide](docs/REPRODUCIBILITY.md)
- [Testing and CI](docs/TESTING.md)

With the authorized local research files and checkpoints present, the aggregation audit can be run from the repository root using `python scripts/audit_retinaai_research.py`. It creates new audited summaries without changing historical files and is separate from the pytest suite.

## Technology stack

- Python, PyTorch, torchvision and Segmentation Models PyTorch
- OpenCV, Albumentations, NumPy and Pillow
- Streamlit, FastAPI and Uvicorn
- pytest, Git and GitHub Actions

## Limitations and intended use

- Small training and validation partitions, with evaluation limited to one dataset.
- No external validation, prospective validation or clinical validation.
- Automatic ONH localization and segmentation can fail on unfamiliar image distributions, acquisition devices or poor-quality fundus images.
- Cup containment is an anatomical constraint, not proof of an accurate segmentation.
- CDR estimates do not constitute a glaucoma diagnosis, and the historical classification experiment has limited specificity.
- The full v2.0.0 inference pipeline has yet to be reevaluated on the held-out set.
- Research artifacts, model redistribution permissions and a fully reproducible training workflow still need to be finalized.

## Author

**Mayuresh Joshi** — Data Science, Machine Learning, Deep Learning and Computer Vision.

## Acknowledgements

Drishti-GS dataset creators, U-Net and MobileNetV2 researchers, and the contributors to PyTorch, Segmentation Models PyTorch and other libraries used in this project.

## Licensing and asset availability

A project distribution license has not yet been selected. Dataset, pretrained weights, fine-tuned checkpoints, demonstration images and third-party software each require their applicable licensing and redistribution permissions to be reviewed. The research data and checkpoints are not bundled with the repository. No permission to redistribute those assets is implied by this README.
