"""Rebuild aggregate RetinaAI research exports without changing the originals.

Run from the RetinaAI repo root in its existing virtual environment.
Only local, already authorized frozen checkpoints are loaded.
Outputs go to research/audited/ (a new directory, never overwritten).
This is an audit of saved records, not a rerun of model inference.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

MODELS = [
    ("Vanilla U-Net", "vanilla_unet", 88, 7763074),
    ("MobileNetV2 U-Net", "mobilenetv2_unet", 40, 4135202),
    ("ResNet34 U-Net", "resnet34_unet", 27, 22569314),
    ("Attention U-Net", "attention_unet", 76, 7850838),
]
ROOT = Path.cwd()
RESEARCH = ROOT / "research"
RESULTS = RESEARCH / "results"
OUTPUT = RESEARCH / "audited"
TOL = 1e-6
SOURCES = {}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def track(path):
    value = digest(path)
    SOURCES[path.relative_to(ROOT).as_posix()] = value
    return value


def read_csv(path):
    track(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    require(bool(rows), f"No rows: {path.name}")
    return rows


def number(value):
    x = float(value)
    require(math.isfinite(x), "Non-finite numeric value in source.")
    return x


def close(a, b):
    return math.isclose(number(a), number(b), rel_tol=1e-6, abs_tol=TOL)


def average(rows, key):
    return mean(number(r[key]) for r in rows)


def flag(value):
    s = str(value).strip().lower()
    if s in ("true", "1", "1.0"):
        return True
    if s in ("false", "0", "0.0"):
        return False
    raise ValueError(f"Unexpected boolean field: {s}")


def sample_ids(rows, count, label):
    ids = {r["image_id"] for r in rows}
    require(len(rows) == count and len(ids) == count and "" not in ids,
            f"{label}: expected {count} unique images")
    return ids


def checked_metrics(stored, computed, label, exceptions=()):
    changes = []
    for key, value in computed.items():
        if key not in stored:
            raise ValueError(f"{label}: missing field {key}")
        if not close(stored[key], value):
            if key not in exceptions:
                raise ValueError(f"{label}: unexpected mismatch in {key}: "
                                 f"stored={stored[key]}, recomputed={value}")
            changes.append({"field": key, "original": number(stored[key]),
                            "corrected": value})
    return changes


def baseline(rows, epoch, params, size, name):
    od, oc = average(rows, "od_dice"), average(rows, "oc_dice")
    signed = [number(r["signed_cdr_error"]) for r in rows]
    for r, error in zip(rows, signed):
        pred = number(r["pred_vertical_cdr"])
        gt = number(r["gt_vertical_cdr"])
        require(close(pred - gt, error) and close(abs(error), r["absolute_cdr_error"]),
                f"{name}: inconsistent CDR error columns")
    return {
        "Model": name,
        "Parameters": params,
        "Checkpoint Epoch": epoch,
        "OD Dice": od,
        "OC Dice": oc,
        "Mean Dice": (od + oc) / 2,
        "OD IoU": average(rows, "od_iou"),
        "OC IoU": average(rows, "oc_iou"),
        "Vertical CDR MAE": mean(abs(e) for e in signed),
        "Vertical CDR RMSE": math.sqrt(mean(e * e for e in signed)),
        "Vertical CDR Bias": mean(signed),
        "Mean Cup Area Error (%)": average(rows, "cup_area_error_pct"),
        "Valid CDR Measurements": len(rows),
        "Anatomically Inconsistent Predictions": sum(number(r["oc_outside_od_pixels"]) > 0 for r in rows),
        "Empty Predictions": sum(flag(r["empty_prediction"]) for r in rows),
        "Model Checkpoint Size (MiB)": size,
    }


def aggregate(rows, prediction_key):
    signed = [number(r["signed_cdr_error"]) for r in rows]
    for r, error in zip(rows, signed):
        number(r[prediction_key])  # All saved records in this experiment have valid CDR.
        require(close(abs(error), r["absolute_cdr_error"]) and
                close(error * error, r["squared_cdr_error"]),
                "Inconsistent CDR error columns")
        require(close((number(r["od_dice"]) + number(r["oc_dice"])) / 2,
                      r["mean_dice"]), "Inconsistent per-image mean Dice")
    return {
        "OD_Dice": average(rows, "od_dice"),
        "OC_Dice": average(rows, "oc_dice"),
        "Mean_Dice": average(rows, "mean_dice"),
        "OD_IoU": average(rows, "od_iou"),
        "OC_IoU": average(rows, "oc_iou"),
        "CDR_MAE": mean(abs(e) for e in signed),
        "CDR_RMSE": math.sqrt(mean(e * e for e in signed)),
        "CDR_Bias": mean(signed),
        "Cup_Area_Error_pct": average(rows, "cup_area_error_pct"),
        "Valid_CDR": len(rows),
        "Anatomical_Violations": sum(flag(r["anatomical_violation"]) for r in rows),
        "Empty_Predictions": sum(flag(r["empty_prediction"]) for r in rows),
        "Boundary_Touches": sum(flag(r["boundary_touch"]) for r in rows),
    }


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    import torch
    require(not OUTPUT.exists(), "research/audited already exists; keep it intact "
            "and move it to a separate backup location if you want to rerun.")
    config_path = RESEARCH / "configs/frozen_config.json"
    track(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    comparison_dir = RESULTS / "comparisons"
    independent = RESULTS / "independent_test"
    architecture = read_csv(comparison_dir / "architecture_benchmark_4_models.csv")
    combined = read_csv(comparison_dir / "combined_research_benchmark_4_models.csv")
    test_summary = read_csv(independent / "final_test_summary.csv")
    test_records = read_csv(independent / "all_models_test_results.csv")
    require(len(test_records) == 204, "Expected 204 saved test records")
    names = {m[0] for m in MODELS}
    for rows, key in [(architecture, "Model"), (combined, "Model"), (test_summary, "model")]:
        require(len(rows) == 4 and {r[key] for r in rows} == names,
                "Unexpected model names in comparison summary")

    rebuilt, corrected_arch, corrected_combined, verified_test, audit = [], [], [], [], []
    common_val_ids = common_test_ids = None
    for name, folder, epoch, params in MODELS:
        checkpoint = ROOT / "models" / f"{folder}.pth"
        sha = track(checkpoint)
        require(sha.lower() == config["checkpoint_hashes"][name].lower(),
                f"{name}: checkpoint hash mismatch")
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        history = read_csv(RESULTS / folder / "training_history.csv")
        best = max(history, key=lambda r: number(r["val_mean_dice"]))
        require(int(number(best["epoch"])) == int(ckpt["epoch"]) == epoch,
                f"{name}: training history and checkpoint epoch mismatch")
        require(close(best["val_mean_dice"], ckpt["best_dice"]),
                f"{name}: training history and checkpoint best Dice mismatch")
        del ckpt
        size = checkpoint.stat().st_size / 1024 ** 2
        val = read_csv(RESULTS / folder / "validation_results.csv")
        ids = sample_ids(val, 10, name + " validation")
        if common_val_ids is None:
            common_val_ids = ids
        require(ids == common_val_ids, "Validation partitions differ")
        old_baseline = read_csv(RESULTS / folder / "baseline_summary.csv")[0]
        new_baseline = baseline(val, epoch, params, size, name)
        exceptions = set(new_baseline) - {"Model", "Parameters", "Model Checkpoint Size (MiB)"} if name == "Attention U-Net" else set()
        changes = checked_metrics(old_baseline,
                    {k: v for k, v in new_baseline.items() if k != "Model"},
                    name + " baseline", exceptions)
        rebuilt.append(new_baseline)

        ablation = read_csv(RESULTS / folder / "postprocessing_results.csv")
        ablation_summary = read_csv(RESULTS / folder / "postprocessing_comparison.csv")
        require(len(ablation) == 30, f"{name}: expected 30 ablation records")
        require({r["method"] for r in ablation} == {"A_Raw", "B_LCC", "C_LCC_Anatomical"},
                f"{name}: unexpected ablation methods")
        metrics = {}
        for method in ("A_Raw", "B_LCC", "C_LCC_Anatomical"):
            group = [r for r in ablation if r["method"] == method]
            require(sample_ids(group, 10, name + " " + method) == ids,
                    "Ablation validation partitions differ")
            summary = next(r for r in ablation_summary if r["method"] == method)
            metrics[method] = aggregate(group, "pred_cdr")
            checked_metrics(summary, metrics[method], name + " " + method)
        raw, clean = metrics["A_Raw"], metrics["C_LCC_Anatomical"]
        # Compare the raw ablation run with the independently recorded raw validation run.
        for key, val_key in [("OD_Dice", "OD Dice"), ("OC_Dice", "OC Dice"),
                             ("CDR_MAE", "Vertical CDR MAE")]:
            require(close(raw[key], new_baseline[val_key]),
                    f"{name}: raw ablation and validation disagree on {key}")

        arch_vals = {
            "Parameters": params, "Size_MiB": size, "Best_Epoch": epoch,
            **{f"Raw_{k}": raw[k] for k in ("OD_Dice", "OC_Dice", "Mean_Dice", "CDR_MAE")},
            **{f"Corrected_{k}": clean[k] for k in ("OD_Dice", "OC_Dice", "Mean_Dice",
                "OD_IoU", "OC_IoU", "CDR_MAE", "CDR_RMSE", "CDR_Bias")},
            **{k: clean[k] for k in ("Cup_Area_Error_pct", "Valid_CDR", "Anatomical_Violations",
                                      "Empty_Predictions")},
        }
        arch_old = next(r for r in architecture if r["Model"] == name)
        arch_changes = checked_metrics(arch_old, arch_vals, name + " architecture table",
                                        ("Best_Epoch",) if name == "Attention U-Net" else ())
        corrected_arch.append({"Model": name, **arch_vals})
        combined_old = next(r for r in combined if r["Model"] == name)
        combined_changes = checked_metrics(combined_old, arch_vals, name + " combined table",
                                            ("Best_Epoch",) if name == "Attention U-Net" else ())
        # Historical CPU benchmark values preserved, not recomputed.
        corrected_combined.append({**combined_old, **arch_vals})

        tests = [r for r in test_records if r["model"] == name]
        tids = sample_ids(tests, 51, name + " held-out test")
        if common_test_ids is None:
            common_test_ids = tids
        require(tids == common_test_ids and not (tids & ids), "Test/validation partitions differ or overlap")
        require(all(flag(r["valid_cdr"]) for r in tests), "Unexpected invalid test CDR")
        test_metrics = {"Images": 51, **aggregate(tests, "pred_vertical_cdr"),
                        "Mean_OD_Coverage": average(tests, "od_roi_coverage"),
                        "Mean_OC_Coverage": average(tests, "oc_roi_coverage"),
                        "Incomplete_Localization": sum(flag(r["localization_incomplete"]) for r in tests),
                        "Preprocessing_Failures": sum(flag(r["preprocessing_failure"]) for r in tests),
                        "CDR_Success_Rate_pct": 100.0}
        old_test = next(r for r in test_summary if r["model"] == name)
        checked_metrics(old_test, test_metrics, name + " test summary")
        verified_test.append({"model": name, **test_metrics})
        audit.append({"model": name, "checkpoint_sha256": sha, "verified_checkpoint_epoch": epoch,
                      "training_history_best_epoch": int(number(best["epoch"])),
                      "checkpoint_hash_matches": True, "validation_images": 10,
                      "held_out_test_images": 51, "test_aggregate_matches": True,
                      "baseline_corrections": changes, "architecture_corrections": arch_changes,
                      "combined_corrections": combined_changes})
        print(f"{name}: checkpoint PASS | validation records PASS | test summary PASS")
        print(f"  Baseline fields corrected: {len(changes)} | epoch: {old_baseline['Checkpoint Epoch']} -> {epoch}")
        print(f"  Test mean Dice: {test_metrics['Mean_Dice']:.6f}; CDR MAE: {test_metrics['CDR_MAE']:.6f}")

    # All checks completed before creating any output.
    OUTPUT.mkdir()
    write_csv(OUTPUT / "baseline_summary_4_models.csv", rebuilt)
    write_csv(OUTPUT / "attention_unet_baseline_summary.csv", [rebuilt[-1]])
    write_csv(OUTPUT / "architecture_benchmark_4_models.csv", corrected_arch)
    write_csv(OUTPUT / "combined_research_benchmark_4_models.csv", corrected_combined)
    write_csv(OUTPUT / "final_test_summary.csv", verified_test)
    report = {
        "scope": "Reaggregation of historical saved records; no new inference or training.",
        "limitations": [
            "A checkpoint hash establishes identity, not the accuracy of persisted predictions.",
            "Parameter counts use previously verified architecture counts.",
            "The saved records do not independently prove every prediction's provenance.",
            "CPU latency figures are historical and were not benchmarked again.",
            "Redistribution permissions and deployed pipeline evaluation remain pending.",
        ],
        "source_sha256": SOURCES,
        "models": audit,
    }
    with (OUTPUT / "audit_report.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print("\nSUCCESS: all four models audited.")
    print("Six aggregate output files saved to research/audited/")
    print("Original checkpoints and research CSVs unchanged. Do not publish automatically.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, StopIteration, TypeError) as e:
        print(f"AUDIT STOPPED: {e}", file=sys.stderr)
        print("Review the discrepancy before accepting or publishing outputs.", file=sys.stderr)
        sys.exit(1)
