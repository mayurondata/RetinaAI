# Reproducibility guide

## What can currently be reproduced?

| Activity | Requirements | Status |
|---|---|---|
| Asset-independent software tests | Source, Python dependencies | Verified locally and in CI |
| Frozen checkpoint loading and inference | Authorized exact checkpoint files | Verified for four architectures |
| Demo regression | Authorized exact demo image and checkpoints | Verified locally |
| Research aggregation audit | Local original research exports and checkpoints | Verified locally; corrected separate outputs |
| Full retraining and deployed held-out reevaluation | Authorized dataset, original splits, full research training/evaluation code and environment | Not yet packaged as a complete reproducible workflow |

Use the installation instructions in the [main README](../README.md) for the verified CPU environment. Python 3.13.14, PyTorch 2.14.1+cpu, torchvision 0.29.1 and SMP 0.5.0 were recorded locally. Refer to the pinned requirements rather than silently updating the inference environment. Historical notebook training used a CUDA environment; it is distinct from the deployment environment.

## Local assets

No assets are obtained automatically by the audit script. For full verification, provide authorized copies at:

```text
models/
  vanilla_unet.pth
  mobilenetv2_unet.pth
  resnet34_unet.pth
  attention_unet.pth
assets/
  demo_fundus.png
research/
  configs/frozen_config.json
  results/
    vanilla_unet/
    mobilenetv2_unet/
    resnet34_unet/
    attention_unet/
    comparisons/
    independent_test/
```

Each model result directory must contain the original `training_history.csv`, `validation_results.csv`, `baseline_summary.csv`, `postprocessing_results.csv` and `postprocessing_comparison.csv`. The comparison directory must contain `architecture_benchmark_4_models.csv` and `combined_research_benchmark_4_models.csv`. The independent test directory must contain `all_models_test_results.csv` and `final_test_summary.csv`.

## Reproduce the research aggregation audit

From the repository root, in the existing virtual environment:

```bash
python scripts/audit_retinaai_research.py
```

The script requires all four frozen checkpoints and the listed historical research exports. It uses their frozen hashes, loads checkpoint metadata safely using weights-only mode, verifies epochs against the training history, checks shared validation/test partitions, reaggregates saved metrics and rejects unexpected mismatches.

The original research files are not edited. Only if the checks pass does the script write six files to a new `research/audited/` directory. It refuses to overwrite an existing audited directory; archive an existing output elsewhere before a deliberate rerun. No GPU is necessary. The script does not train models, generate new predictions or access the network.

Expected local audit milestone: all four checkpoints and test summaries passed; Attention U-Net had eleven corrected baseline fields and epoch 27 changed to 76. The other baselines required no material corrections.

## Plan for full held-out reevaluation

A future reproducible evaluation should:
1. Freeze or verify the original train/validation/test partition IDs and authorized data.
2. Record code commit, checkpoints, dependency versions and hardware.
3. Run the deployed `RetinaAnalyzer` on each full-resolution held-out photograph without passing annotations into inference.
4. Evaluate restored masks against the held-out annotations and log failures, Dice, IoU, CDR errors and timing.
5. Compare against the original notebook metrics without tuning on the held-out set.
6. Document uncertainty and evaluate an external dataset as a separate experiment.

The current project does not claim that this future rerun has already occurred.

## Local-only and public assets

Preserve original exports and audit outputs locally. Do not stage the entire research directory. Publish only reviewed, authorized aggregate material and source code; raw dataset images, per-image labels/records, private paths, split identifiers and checkpoint weights require separate review. An audit report includes source hashes and relative paths and also requires publication review.

See [TESTING.md](TESTING.md) and [EXPERIMENTAL_RESULTS.md](EXPERIMENTAL_RESULTS.md).
