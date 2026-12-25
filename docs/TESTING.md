# Testing and continuous integration

RetinaAI uses pytest for automated software verification and GitHub Actions for continuous integration.

## Installation and execution

Install the application dependencies as described in [README.md](../README.md), then install test dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Asset-independent tests (the CI command):

```bash
python -m pytest -v -m "not integration"
```

Real-checkpoint tests, with authorized local demo and checkpoint files:

```bash
python -m pytest -v -m integration
```

Full suite:

```bash
python -m pytest -v
```

## Responsibilities

| File | Coverage |
|---|---|
| `test_core.py` | Geometry and CDR measurement, connected components, containment, mask restoration, image validation and boundary flags |
| `test_quality_checks.py` | PNG/JPEG decoding, BGR output, malformed/unsupported image handling, size/dimension and blank-image checks |
| `test_model_loader_unit.py` | Registry, discovery, missing/unknown models, hash checks before deserialization, frozen metadata and analyzer identity |
| `test_inference_pipeline.py` | End-to-end controlled synthetic predictions and expected warning/measurement behavior |
| `test_real_model_integration.py` | Four-model actual-checkpoint inference regression on the exact authorized demo image |

The real-image regression checks binary masks, original image dimensions, ROI output resolution, containment, result model identity and experimental threshold behavior. The three morphological values are compared with earlier predictions using absolute tolerance 0.005; these baselines are not reference annotations or clinical ground truth. Tests skip when necessary local assets are absent.

## Recorded verification

| Check | Recorded result |
|---|---|
| Unit and synthetic inference | 52 passed |
| Local real-checkpoint integration | 4 passed |
| Total local pytest suite | 56 passed |
| Four-model checkpoint compatibility | 4/4 passed |
| Generalized loader and backward compatibility | Passed |
| GitHub Actions | Core and API checks passed on main at 7bf50f2 |

The tests were verified with Windows Python 3.13.14 and pytest 9.2.0; the CI configuration uses Ubuntu, Python 3.13 and CPU PyTorch dependencies. The CI workflow file is `.github/workflows/ci.yml`; it runs on pushes and pull requests to develop and main. It intentionally excludes integration tests requiring private assets.

## Research audit (separate from pytest)

```bash
python scripts/audit_retinaai_research.py
```

This opt-in script checks the saved research metrics and frozen checkpoints using private local artifacts. It passed on all four models on 20 December 2026. It is not included in the 56-test pytest count and should not run in public CI with missing research assets.

## API checks

Run `python -m unittest discover -s api_checks -v` after installing requirements-api.txt. The 10 controlled checks run separately from pytest in the RetinaAI API checks workflow. The local `python check_api_local.py` check uses four actual checkpoints and the authorized demo image to compare 12 measurements against direct CPU predictions. See [API.md](API.md).

## Verification boundaries

Passing automated tests establishes the specific software behaviors tested. It does not establish segmentation quality, clinical safety or clinical validation. The planned held-out deployment and external-data evaluations are separate from the software test suite.

Related: [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
