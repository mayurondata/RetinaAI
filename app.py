"""RetinaAI V2 — single-model and comparative research dashboard."""
import csv
import hashlib
import io
import json
import logging
import zipfile
from pathlib import Path

import cv2
import torch
import streamlit as st

from retinaai.core import RetinaAnalyzer
from retinaai.model_loader import (
    DEFAULT_MODEL,
    create_analyzer,
    get_available_models,
    get_model_info,
)
from retinaai.quality_checks import decode_image

ROOT = Path(__file__).resolve().parent
DEMO_PATH = ROOT / "assets" / "demo_fundus.png"
LOGGER = logging.getLogger(__name__)

st.set_page_config(
    page_title="RetinaAI V2",
    page_icon="👁️",
    layout="wide",
)


@st.cache_resource(max_entries=2)
def get_analyzer(model_name):
    """Cache by architecture, not by uploaded image."""
    torch.set_num_threads(2)
    return create_analyzer(model_name=model_name, device="cpu")


def show_bgr(image, caption, width=None):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if width is None:
        st.image(rgb, caption=caption)
    else:
        st.image(rgb, caption=caption, width=width)


def format_metric(value):
    return f"{value:.4f}" if value is not None else "Unavailable"


def encode_png(image):
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("PNG encoding failed.")
    return encoded.tobytes()


def clear_analysis():
    st.session_state.pop("analysis", None)
    st.session_state.pop("analysis_key", None)
    st.session_state.pop("analysis_errors", None)


st.markdown("""
<style>
.block-container {max-width: 1240px; padding-top: 3.8rem; padding-bottom: 3rem;}
[data-testid="stMetric"] {padding: .85rem 1rem; border: 1px solid rgba(127,145,158,.28);
border-radius: 14px; background: rgba(22,158,145,.045);}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums; font-size: 1.75rem;}
[data-testid="stImage"] img {border-radius: 12px;}
[data-testid="stSidebar"] [data-testid="stMetric"] {padding: .45rem .7rem;}
[data-testid="stSidebar"] [data-testid="stMetricValue"] {font-size: 1.25rem;}
</style>
""", unsafe_allow_html=True)
st.title("RetinaAI")
st.caption("Optic disc and cup segmentation  ·  Research use only. This tool cannot diagnose or rule out glaucoma.")

available_models = get_available_models()
if not available_models:
    clear_analysis()
    st.error("No model checkpoints found. Check the models directory.")
    st.stop()

# Both analysis modes share the same model registry and preprocessing.
with st.sidebar:
    st.header("Analysis settings")
    mode = st.radio(
        "Mode", ["Single model", "Compare models"], key="analysis_mode"
    )
    st.divider()
    st.subheader("Segmentation models")
    if mode == "Single model":
        model_name = st.selectbox(
            "Architecture",
            options=available_models,
            index=available_models.index(DEFAULT_MODEL)
            if DEFAULT_MODEL in available_models else 0,
            key="selected_architecture",
        )
        selected_models = [model_name]
        info = get_model_info(model_name)
        with st.expander("Model details"):
            st.write(f"{info['parameters']:,} parameters")
            if info["size_mib"] is not None:
                st.write(f"{info['size_mib']:.2f} MiB  ·  Epoch {info['epoch']}")
            if model_name == DEFAULT_MODEL:
                st.markdown("**Drishti-GS · 51 test images**")
                st.write("Disc Dice 96.79%  ·  Cup Dice 89.57%")
                st.write("Mean Dice 93.18%  ·  vCDR MAE 0.04743")
                st.caption("Historical averages across the test set. Individual image accuracy may differ.")
    else:
        chosen = st.multiselect(
            "Architectures", options=available_models,
            default=available_models, key="comparison_architectures",
        )
        # Registry order remains stable even if selection order changes.
        selected_models = [name for name in available_models if name in chosen]
        st.caption("Choose at least two architectures for a comparison.")
        st.write(f"Selected models: {len(selected_models)}")
    st.write("Inference device: CPU")

if mode == "Compare models" and len(selected_models) < 2:
    clear_analysis()
    st.warning("Select at least two architectures in the sidebar.")
    st.stop()

# Image selection and authorization.
with st.sidebar:
    st.divider()
    source = st.radio("Image source", ["Demo image", "Upload image"],
                      index=0 if DEMO_PATH.is_file() else 1, horizontal=True)
    data = None
    if source == "Demo image":
        if DEMO_PATH.is_file():
            data = DEMO_PATH.read_bytes()
        else:
            st.warning("Demo unavailable. Choose Upload image.")
    else:
        consent = st.checkbox("I have permission to use this de-identified research image.")
        uploaded = st.file_uploader("Fundus image (JPEG or PNG)", type=["jpg", "jpeg", "png"],
                                    max_upload_size=15, disabled=not consent)
        if consent and uploaded is not None:
            data = uploaded.getvalue()

if data is None:
    st.info("Choose an authorized fundus image in the sidebar to begin.")
    clear_analysis()
    st.stop()

# Invalidate the previous result on any change in the image OR model.
analysis_key = (hashlib.sha256(data).hexdigest(), mode, tuple(selected_models))
if st.session_state.get("analysis_key") != analysis_key:
    clear_analysis()
    st.session_state["analysis_key"] = analysis_key

try:
    image = decode_image(data)
except ValueError as error:
    clear_analysis()
    st.error(str(error))
    st.stop()

with st.sidebar:
    st.caption(f"{image.shape[1]} × {image.shape[0]} pixels")
    button_label = "Analyze image" if mode == "Single model" else f"Compare {len(selected_models)} models"
    run_requested = st.button(button_label, type="primary", width="stretch")

if not run_requested and st.session_state.get("analysis") is None:
    left, right = st.columns([3, 2], gap="large")
    with left:
        show_bgr(image, "Original fundus", width="stretch")
    with right:
        st.subheader("Ready for analysis")
        st.write("Selected models" if len(selected_models) > 1 else "Selected model")
        for name in selected_models:
            st.markdown(f"• **{name}**")
        run_requested = st.button(button_label, type="primary", key="start_analysis", width="stretch")
        st.caption("Check that the optic disc is visible and in focus before running the analysis.")

if run_requested:
    st.session_state.pop("analysis", None)
    st.session_state.pop("analysis_errors", None)
    results = {}
    errors = {}
    with st.spinner("Analyzing retinal image..."):
        progress = st.progress(0, text="Loading selected models...")
        for index, name in enumerate(selected_models):
            progress.progress(index / len(selected_models), text=f"Analyzing with {name}...")
            try:
                # Sequential inference limits CPU memory use and isolates failures.
                analyzer = get_analyzer(name)
                prediction = analyzer.predict(image.copy())
                if prediction["model"] != name:
                    raise RuntimeError("Unexpected model identity.")
                results[name] = prediction
            except Exception:
                LOGGER.exception("RetinaAI inference failed for %s", name)
                errors[name] = "Inference failed; inspect the local terminal and model configuration."
            progress.progress((index + 1) / len(selected_models))
        progress.empty()
    st.session_state["analysis"] = results
    st.session_state["analysis_errors"] = errors
    st.rerun()

results = st.session_state.get("analysis")
if results is None:
    st.stop()
errors = st.session_state.get("analysis_errors", {})

# Never render results that do not belong to the current image and selection.
if set(results) | set(errors) != set(selected_models):
    clear_analysis()
    st.warning("Selection changed. Run analysis again.")
    st.stop()

for name, message in errors.items():
    st.error(f"{name}: {message}")

if not results:
    st.stop()


def result_report(name, prediction, error=None):
    info = get_model_info(name)
    return {
        "model": name,
        "checkpoint_epoch": info["epoch"],
        "parameters": info["parameters"],
        "checkpoint_size_mib": info["size_mib"],
        "status": prediction["status"] if prediction else "error",
        "vertical_cdr": prediction["vertical_cdr"] if prediction else None,
        "horizontal_cdr": prediction["horizontal_cdr"] if prediction else None,
        "area_ratio": prediction["area_ratio"] if prediction else None,
        "processing_time_ms": prediction["processing_time_ms"] if prediction else None,
        "warnings": prediction["warnings"] if prediction else [],
        "error": error,
        "research_only": True,
    }


def comparison_csv(rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow({**row, "warnings": json.dumps(row["warnings"])})
    return output.getvalue().encode("utf-8-sig")


def comparison_zip(rows, predictions):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("model_comparison.json", json.dumps(rows, indent=4, allow_nan=False))
        archive.writestr("model_comparison.csv", comparison_csv(rows))
        for name, prediction in predictions.items():
            prefix = Path(get_model_info(name)["filename"]).stem
            archive.writestr(f"{prefix}/overlay.png", encode_png(prediction["overlay"]))
            archive.writestr(f"{prefix}/optic_disc.png", encode_png(prediction["od_mask"].astype("uint8") * 255))
            archive.writestr(f"{prefix}/optic_cup.png", encode_png(prediction["oc_mask"].astype("uint8") * 255))
            roi_overlay = RetinaAnalyzer.create_overlay(
                prediction["processed_image"], prediction["roi_od"], prediction["roi_oc"]
            )
            archive.writestr(f"{prefix}/roi_overlay.png", encode_png(roi_overlay))
    return output.getvalue()


if mode == "Compare models":
    st.divider()
    st.subheader("Model comparison")
    st.caption("All selected architectures use the same image and frozen preprocessing. "
               "Without reference masks, differences cannot establish which prediction is more accurate.")

    rows = [result_report(name, results.get(name), errors.get(name)) for name in selected_models]
    display_rows = [
        {
            "Architecture": row["model"],
            "Status": row["status"],
            "Vertical CDR": format_metric(row["vertical_cdr"]),
            "Horizontal CDR": format_metric(row["horizontal_cdr"]),
            "Area ratio": format_metric(row["area_ratio"]),
            "Time (s)": f"{row['processing_time_ms'] / 1000:.3f}"
            if row["processing_time_ms"] is not None else "Unavailable",
            "Parameters (M)": f"{row['parameters'] / 1_000_000:.2f}",
        } for row in rows
    ]
    st.dataframe(display_rows, hide_index=True, width="stretch")
    st.caption("Processing times reflect this execution, not a controlled latency benchmark.")

    view = st.radio("Compare the same view across models",
                    ["Disc and cup", "Full image", "Disc mask", "Cup mask"],
                    horizontal=True, key="compare_view")
    st.caption("Green contour = optic disc   ·   Red contour = optic cup")
    for start in range(0, len(selected_models), 2):
        for column, name in zip(st.columns(2, gap="medium"), selected_models[start:start+2]):
            with column, st.container(border=True):
                st.markdown(f"**{name}**")
                p = results.get(name)
                if p is None:
                    st.warning("No result available.")
                    continue
                if p["status"] != "success":
                    st.warning("Needs review. Measurements unavailable.")
                else:
                    st.caption(f"Vertical CDR {format_metric(p['vertical_cdr'])}  ·  Horizontal CDR {format_metric(p['horizontal_cdr'])}")
                if view == "Disc and cup":
                    crop = RetinaAnalyzer.create_overlay(p["processed_image"], p["roi_od"], p["roi_oc"])
                    show_bgr(crop, "Optic nerve head", width="stretch")
                elif view == "Full image":
                    show_bgr(p["overlay"], "Full-resolution overlay", width="stretch")
                else:
                    key = "roi_od" if view == "Disc mask" else "roi_oc"
                    st.image(p[key].astype("uint8") * 255, caption=view, width="stretch")
                for warning in p["warnings"]:
                    st.warning(warning)
    with st.expander("Original fundus image"):
        show_bgr(image, "Original image", width=520)

    st.divider()
    st.subheader("Export comparison")
    st.caption("Downloads include every selected model's recorded status. Image files are included only for completed predictions.")
    export_cols = st.columns(3)
    export_cols[0].download_button(
        "Download comparison CSV", comparison_csv(rows),
        file_name="retinaai_model_comparison.csv", mime="text/csv",
    )
    export_cols[1].download_button(
        "Download comparison JSON", json.dumps(rows, indent=4, allow_nan=False),
        file_name="retinaai_model_comparison.json", mime="application/json",
    )
    export_cols[2].download_button(
        "Download all results (ZIP)", comparison_zip(rows, results),
        file_name="retinaai_model_comparison.zip", mime="application/zip",
    )
    st.caption("Research only. CDR measurements are experimental estimates, not glaucoma diagnoses.")
    st.caption("RetinaAI V2 | Research prototype")
    st.stop()

model_name = selected_models[0]
info = get_model_info(model_name)
result = results[model_name]

st.divider()
st.subheader(result["model"])
if result["status"] != "success":
    st.warning("Segmentation needs review. Measurements unavailable.")
for warning in result["warnings"]:
    st.warning(warning)
for col, (label, key) in zip(st.columns(4), [
    ("Vertical CDR", "vertical_cdr"), ("Horizontal CDR", "horizontal_cdr"),
    ("Cup / disc area", "area_ratio"), ("Processing time", "processing_time_ms")
]):
    value = result[key]
    if key == "processing_time_ms":
        display = f"{value / 1000:.2f} s"
    else:
        display = format_metric(value) if result["status"] == "success" else "—"
    col.metric(label, display)

overview, masks, original = st.tabs(["Segmentation", "Binary masks", "Original image"])
with overview:
    st.caption("Green contour = optic disc   ·   Red contour = optic cup")
    full, focus = st.columns([1.17, 1], gap="medium")
    with full:
        show_bgr(result["overlay"], "Full fundus overlay", width="stretch")
    with focus:
        crop = RetinaAnalyzer.create_overlay(result["processed_image"], result["roi_od"], result["roi_oc"])
        show_bgr(crop, "Optic nerve head detail", width="stretch")
with masks:
    for column, key, label in zip(st.columns(2), ["roi_od", "roi_oc"], ["Optic disc", "Optic cup"]):
        with column:
            st.image(result[key].astype("uint8") * 255, caption=label, width="stretch")
with original:
    full, focus = st.columns([1.17, 1], gap="medium")
    with full:
        show_bgr(result["original_image"], "Original fundus", width="stretch")
    with focus:
        show_bgr(result["processed_image"], "Preprocessed region", width="stretch")
st.caption("Inspect both boundaries before interpreting the measurements. A completed analysis can still contain segmentation errors.")
st.divider()
st.subheader("Export results")
report = result_report(model_name, result)
prefix = Path(info["filename"]).stem
d1, d2, d3, d4 = st.columns(4)
d1.download_button(
    "Download overlay", encode_png(result["overlay"]),
    file_name=f"{prefix}_overlay.png", mime="image/png",
)
d2.download_button(
    "Download OD mask", encode_png(result["od_mask"].astype("uint8") * 255),
    file_name=f"{prefix}_optic_disc.png", mime="image/png",
)
d3.download_button(
    "Download OC mask", encode_png(result["oc_mask"].astype("uint8") * 255),
    file_name=f"{prefix}_optic_cup.png", mime="image/png",
)
d4.download_button(
    "Download measurements", json.dumps(report, indent=4, allow_nan=False),
    file_name=f"{prefix}_measurements.json", mime="application/json",
)

st.caption("RetinaAI V2 | Research prototype")
