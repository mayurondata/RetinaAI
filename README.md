# RetinaAI — Automated Retinal Image Analysis

An end-to-end deep learning system for automated optic disc (OD) and optic cup (OC) segmentation, quantitative cup-to-disc ratio estimation, and glaucoma screening assistance from retinal fundus images.

RetinaAI combines lightweight deep learning, medical image preprocessing, anatomical postprocessing, and an interactive web application to provide interpretable retinal image analysis.

> Research prototype. Not intended for clinical diagnosis.

## Key Features

- Automated optic nerve head (ONH) localization
- Region of interest (ROI) extraction
- CLAHE-based image enhancement
- Optic disc and optic cup segmentation
- Anatomically consistent mask postprocessing
- Vertical cup-to-disc ratio (vCDR) estimation
- Horizontal cup-to-disc ratio (hCDR) estimation
- Cup-to-disc area ratio estimation
- Full-resolution segmentation overlays
- Experimental CDR threshold assessment
- Input image validation
- CPU-compatible standalone inference engine
- Interactive Streamlit web application

## System Architecture

```mermaid
flowchart TD
    A[Retinal Fundus Image] --> B[Input Validation]
    B --> C[ONH Localization]
    C --> D[ROI Extraction]
    D --> E[CLAHE and Normalization]
    E --> F[MobileNetV2 U-Net]
    F --> G[OD and OC Segmentation]
    G --> H[Anatomical Postprocessing]
    H --> I[CDR Estimation]
    H --> J[Full Resolution Mask Restoration]
    I --> K[Interactive Dashboard]
    J --> K
```

## Dataset

The models were developed and evaluated using the Drishti-GS retinal fundus image dataset.

| Dataset Partition       | Images |
| ----------------------- | -----: |
| Training and Validation |     50 |
| Independent Test Set    |     51 |
| Total                   |    101 |

The original training partition was further divided into 40 training images and 10 validation images.

The independent test set contains 38 glaucomatous and 13 normal images.

Ground-truth annotations were used for supervised optic disc and optic cup segmentation.

## Comparative Architecture Study

Four semantic segmentation architectures were implemented and evaluated:

1. Vanilla U-Net
2. MobileNetV2 U-Net
3. ResNet34 U-Net
4. Attention U-Net

MobileNetV2 U-Net was selected for application deployment based on its validation performance and computational efficiency.

## Independent Test-Set Results

Results obtained on the 51-image Drishti-GS test partition:

| Model             |    OD Dice |    OC Dice |  Mean Dice |   vCDR MAE |
| ----------------- | ---------: | ---------: | ---------: | ---------: |
| Vanilla U-Net     |     95.72% |     86.47% |     91.09% |     0.0662 |
| MobileNetV2 U-Net | **96.79%** | **89.57%** | **93.18%** | **0.0474** |
| ResNet34 U-Net    |     95.95% |     88.93% |     92.44% |     0.0700 |
| Attention U-Net   |     95.84% |     87.00% |     91.42% |     0.0590 |

### MobileNetV2 U-Net Highlights

- Optic Disc Dice: 96.79%
- Optic Cup Dice: 89.57%
- Mean Dice: 93.18%
- Vertical CDR MAE: 0.0474
- Vertical CDR RMSE: 0.0609
- Valid CDR measurements: 51/51
- Anatomical violations after postprocessing: 0

These results represent dataset-specific experimental performance and do not establish clinical effectiveness.

## Computational Efficiency

| Model             | Parameters | Checkpoint Size | Mean CPU Latency |
| ----------------- | ---------: | --------------: | ---------------: |
| Vanilla U-Net     |      7.76M |       29.68 MiB |       1615.42 ms |
| MobileNetV2 U-Net |  **4.14M** |   **16.04 MiB** |    **298.89 ms** |
| ResNet34 U-Net    |     22.57M |       86.26 MiB |        669.52 ms |
| Attention U-Net   |      7.85M |       30.02 MiB |       1674.95 ms |

Compared with Vanilla U-Net, MobileNetV2 U-Net achieved:

- 46.73% fewer model parameters
- Approximately 45.95% smaller checkpoint size
- Approximately 5.40x faster CPU model inference
- Improved segmentation performance
- Reduced vertical CDR estimation error

CPU benchmarking was performed using two CPU threads and 30 inference runs per architecture.

Reported latency is model inference latency rather than total application processing time. Performance may vary across hardware environments.

## Anatomical Postprocessing

The postprocessing pipeline includes:

- Largest connected component extraction
- Removal of isolated segmentation artifacts
- Optic cup containment within the optic disc
- Boundary and anatomical consistency checks

### Postprocessing Ablation Study

Vanilla U-Net validation results:

| Metric                | Raw Prediction | Corrected Prediction |
| --------------------- | -------------: | -------------------: |
| OD Dice               |         0.9622 |               0.9667 |
| OC Dice               |         0.8596 |               0.8610 |
| Mean Dice             |         0.9109 |               0.9138 |
| Vertical CDR MAE      |         0.1631 |               0.0768 |
| Vertical CDR RMSE     |         0.2240 |               0.0873 |
| Anatomical Violations |              2 |                    0 |

Postprocessing reduced vertical CDR MAE by approximately 52.9% on the validation set.

## Experimental CDR-Based Classification

A vertical CDR threshold of 0.69 was selected using the 10-image validation partition and evaluated on the independent test set.

| Metric            | Result |
| ----------------- | -----: |
| Accuracy          | 78.43% |
| Sensitivity       | 86.84% |
| Specificity       | 53.85% |
| Balanced Accuracy | 70.34% |
| Precision         | 84.62% |
| F1 Score          | 85.71% |
| ROC-AUC           | 0.8704 |

Due to the limitations of CDR-only classification, the application emphasizes quantitative anatomical measurements rather than definitive glaucoma diagnosis.

The experimental threshold is not a clinically validated diagnostic cutoff.

## Technology Stack

- Python
- PyTorch
- Torchvision
- Segmentation Models PyTorch
- OpenCV
- Albumentations
- NumPy
- Pillow
- Streamlit
- Git and GitHub

## Repository Structure

```text
RetinaAI/
├── .streamlit/
│   └── config.toml
├── assets/
│   └── README.md
├── models/
│   └── README.md
├── retinaai/
│   ├── __init__.py
│   ├── core.py
│   ├── model_loader.py
│   ├── quality_checks.py
│   └── settings.json
├── app.py
├── requirements.txt
├── requirements-torch.txt
├── CHANGELOG.md
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the Repository

Clone this repository using its GitHub clone URL and navigate to the project directory.

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-torch.txt
python -m pip install -r requirements.txt
python -m pip check
```

Use a compatible Python version and PyTorch installation for your operating system.

### 4. Prepare Model and Demo Assets

The trained model checkpoint and demonstration fundus image are not distributed directly through this repository.

Place the required files at:

```text
models/mobilenetv2_unet.pth
assets/demo_fundus.png
```

Refer to the README files inside the respective directories.

### 5. Launch the Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, typically:

http://localhost:8501

## Application Workflow

1. Upload a retinal fundus image.
2. Validate the input image.
3. Automatically localize the optic nerve head.
4. Segment the optic disc and optic cup.
5. Apply anatomical postprocessing.
6. Calculate quantitative CDR measurements.
7. Display segmentation masks and image overlays.

## Model Selection

MobileNetV2 U-Net is the default application model because it provides a favorable balance between segmentation performance, model size, and computational efficiency.

The remaining architectures are retained as research benchmarks.

## Limitations

- Relatively small training and validation datasets.
- Evaluation currently limited to Drishti-GS.
- External dataset validation is required.
- Performance may vary across imaging devices and image quality.
- Optic cup segmentation is more challenging than optic disc segmentation.
- CDR alone is insufficient for definitive glaucoma diagnosis.
- The experimental threshold requires further validation.
- The application has not been clinically validated.

## Development Roadmap

- [x] Dataset preparation and preprocessing
- [x] Vanilla U-Net baseline
- [x] MobileNetV2 U-Net
- [x] ResNet34 U-Net
- [x] Attention U-Net
- [x] Comparative architecture evaluation
- [x] Anatomical postprocessing
- [x] Independent test-set evaluation
- [x] CDR estimation and classification experiment
- [x] CPU inference benchmarking
- [x] Standalone inference engine
- [x] Streamlit application
- [x] Local application verification
- [ ] Research artifact organization
- [ ] FastAPI backend
- [ ] React and TypeScript frontend
- [ ] Automated testing
- [ ] External dataset validation
- [ ] ONNX inference optimization
- [ ] Docker containerization
- [ ] CI/CD pipeline
- [ ] Cloud deployment

## Author

**Mayuresh Joshi**

Interests: Data Science, Machine Learning, Deep Learning,
Computer Vision and Applied Artificial Intelligence.

## Acknowledgements

- Drishti-GS dataset creators
- U-Net architecture researchers
- MobileNetV2 architecture researchers
- PyTorch and Segmentation Models PyTorch contributors

## Disclaimer

RetinaAI is an academic research and software engineering project.

It is intended for research and educational purposes only.
Its outputs must not be interpreted as medical diagnoses
or substitutes for professional ophthalmological assessment.

## License

A distribution license will be selected after reviewing
applicable dataset, model and software licensing requirements.
