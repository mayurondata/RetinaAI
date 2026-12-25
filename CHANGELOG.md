# Changelog

All notable changes to RetinaAI will be documented here.

## [2.0.0] - 2026-12-25

### Added

- Local FastAPI measurement endpoints, interactive Swagger documentation and a separate API CI workflow.
- Single-model image tabs, measurement cards and synchronized comparison views in Streamlit.
- Ten controlled API checks and a local four-model comparison against direct inference.
- Training-compatible custom Vanilla U-Net and Attention U-Net architecture definitions.
- Generalized model registry and loader for Vanilla U-Net, MobileNetV2 U-Net, ResNet34 U-Net and Attention U-Net.
- Per-model checkpoint verification, including SHA-256 integrity, frozen preprocessing metadata, strict state-dictionary loading and expected parameter counts.
- Single-model selection and multi-model comparative analysis in the main Streamlit application.
- Side-by-side ROI segmentation overlays, OD/OC masks, quantitative measurements and processing times.
- Comparative CSV, JSON and ZIP downloads, alongside per-model exports.
- Checkpoint inspection, four-model verification, model loader testing and real-image inference scripts.
- Automated pytest suite covering quality checks, model loader behavior, core processing, synthetic inference and real-checkpoint integration.
- GitHub Actions CI for asset-independent tests on main and develop.
- Technical documentation: architecture, model card, dataset, experimental results, reproducibility, and testing.
- Opt-in local research aggregation audit script; original research files preserved.

### Changed

- MobileNetV2 U-Net remains the preferred default, while all four architectures can now run in the application.
- The generalized loader preserves the existing V1 loader calling convention.
- The V2 dashboard uses research-oriented morphological measurements rather than threshold flags or diagnostic labels.
- Generated inference outputs and private model/data assets remain excluded from version control.
- README now describes the V2 application and separates recorded research metrics from software verification.

### Fixed

- Corrected historical Attention U-Net validation reporting in separate audited exports: checkpoint epoch 27 to 76, with eleven baseline fields recalculated from saved validation records. Dependent architecture and combined benchmark summaries were updated; original exports remain unchanged.

### Verified

- Four-model checkpoint compatibility: 4/4 passed.
- Generalized loader and V1 backward compatibility: passed.
- Four-model real fundus image inference: 4/4 passed.
- Asset-independent automated tests: 52 passed.
- Local real-checkpoint integration tests: 4 passed.
- Complete local automated test suite: 56 passed.
- Both CI workflows passed on main at `7bf50f2`.
- Ten additional API tests passed locally. All 12 demo measurements matched direct inference across four models.
- Local research aggregation audit: all four frozen checkpoints, validation/ablation records and held-out summaries passed on 2026-12-20. This verifies saved records, not a fresh evaluation of model predictions.

These are software verification results, not new segmentation accuracy or clinical validation results.

### Pending

- Research artifact organization and distribution permissions; full prediction-level provenance and deployed evaluation remain pending.
- Reproducible held-out evaluation of the deployed pipeline and external dataset validation.
- Docker containerization.
- React and TypeScript dashboard.
- ONNX model export and performance assessment.
- Cloud deployment and continuous delivery.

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
