# Changelog

All notable changes to RetinaAI will be documented here.

## [Unreleased]

### Planned

- FastAPI inference backend
- React and TypeScript dashboard
- Automated testing
- External dataset validation
- ONNX model export
- Docker containerization
- CI/CD integration
- Cloud deployment

## [1.0.0] - 2026-12-19

### Added

- Drishti-GS dataset preprocessing pipeline.
- Automated optic nerve head localization.
- CLAHE-based retinal image enhancement.
- Vanilla U-Net segmentation baseline.
- MobileNetV2 U-Net segmentation architecture.
- ResNet34 U-Net segmentation architecture.
- Attention U-Net segmentation architecture.
- Four-model comparative architecture evaluation.
- Anatomical segmentation postprocessing.
- Largest connected component extraction.
- Vertical and horizontal CDR estimation.
- Cup-to-disc area ratio estimation.
- Independent 51-image test-set evaluation.
- Experimental CDR-based classification.
- CPU inference benchmarking.
- Standalone modular inference engine.
- Full-resolution segmentation mask restoration.
- Input image quality validation.
- Interactive Streamlit application.
- CPU-compatible local application execution.
- Project documentation and model registry.

### Model Performance

MobileNetV2 U-Net independent test-set results:

- OD Dice: 96.79%
- OC Dice: 89.57%
- Mean Dice: 93.18%
- Vertical CDR MAE: 0.0474
- Vertical CDR RMSE: 0.0609

### Known Limitations

- External dataset validation is pending.
- CDR-based classification has limited specificity.
- The application is not clinically validated.
- Model checkpoint and demo image distribution are pending.
