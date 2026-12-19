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


st.title("RetinaAI")
st.caption("Optic disc and optic cup segmentation")
st.info(
    "Research and educational use only. This application is not clinically "
    "validated and must not be used for medical diagnosis."
)

available_models = get_available_models()
if not available_models:
    clear_analysis()
    st.error("No model checkpoints found. Check the models directory.")
    st.stop()

# Both analysis modes share the same model registry and preprocessing.
with st.sidebar:
    st.header("Analysis mode")
    mode = st.radio(
        "Mode", ["Single model", "Compare models"], key="analysis_mode"
    )
    st.divider()
    st.header("Segmentation models")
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
        st.caption("Recommended default" if model_name == DEFAULT_MODEL else "Research alternative")
        st.metric("Parameters", f"{info['parameters'] / 1_000_000:.2f} M")
        st.metric("Checkpoint size", f"{info['size_mib']:.2f} MiB"
                  if info["size_mib"] is not None else "Unavailable")
        st.write(f"Checkpoint epoch: {info['epoch']}")
        if model_name == DEFAULT_MODEL:
            st.divider()
            st.subheader("Drishti-GS test results")
            st.metric("Optic Disc Dice", "96.79%")
            st.metric("Optic Cup Dice", "89.57%")
            st.metric("Mean Dice", "93.18%")
            st.metric("Vertical CDR MAE", "0.04743")
            st.caption("Aggregate results on 51 test images; not confidence scores for this image.")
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
source = st.radio("Image source", ["Demo image", "Upload image"], horizontal=True)
data = None
if source == "Demo image":
    if DEMO_PATH.is_file():
        data = DEMO_PATH.read_bytes()
    else:
        st.warning("Demo image is missing. Choose Upload image instead.")
else:
    st.caption("Use only authorized, de-identified research retinal fundus images.")
    consent = st.checkbox("I confirm that this is an authorized research fundus image.")
    uploaded = st.file_uploader(
        "Upload retinal fundus image",
        type=["jpg", "jpeg", "png"],
        max_upload_size=15,
        disabled=not consent,
    )
    if consent and uploaded is not None:
        data = uploaded.getvalue()

if data is None:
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

st.subheader("Input image")
show_bgr(image, "Original retinal fundus image", width=500)

button_label = "Analyze retinal image" if mode == "Single model" else "Compare selected models"
if st.button(button_label, type="primary"):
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
    st.header("Model comparison")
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
    st.dataframe(display_rows, hide_index=True)
    st.caption("Processing times reflect this execution, not a controlled latency benchmark.")

    st.subheader("Segmentation overlays and masks")
    st.caption("Green contour: optic disc. Red contour: optic cup. All ROI images use the same scale.")
    for start_index in range(0, len(selected_models), 2):
        names = selected_models[start_index:start_index + 2]
        columns = st.columns(2)
        for column, name in zip(columns, names):
            with column:
                st.markdown(f"**{name}**")
                prediction = results.get(name)
                if prediction is None:
                    st.warning("No segmentation available.")
                    continue
                if prediction["status"] != "success":
                    st.warning("Segmentation needs review; measurements unavailable.")
                else:
                    st.caption(
                        f"Vertical CDR: {format_metric(prediction['vertical_cdr'])} | "
                        f"Horizontal CDR: {format_metric(prediction['horizontal_cdr'])}"
                    )
                roi_overlay = RetinaAnalyzer.create_overlay(
                    prediction["processed_image"], prediction["roi_od"], prediction["roi_oc"]
                )
                show_bgr(roi_overlay, "ONH segmentation overlay", width=300)
                od_col, oc_col = st.columns(2)
                with od_col:
                    st.image(prediction["roi_od"].astype("uint8") * 255, caption="Optic disc")
                with oc_col:
                    st.image(prediction["roi_oc"].astype("uint8") * 255, caption="Optic cup")
                for warning in prediction["warnings"]:
                    st.warning(warning)
                with st.expander("Full-resolution overlay"):
                    show_bgr(prediction["overlay"], "Original image coordinates")

    st.divider()
    st.header("Export comparison")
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
st.header("Segmentation results")
st.caption(f"Architecture: {result['model']}")

if result["status"] != "success":
    st.warning("Segmentation needs review. Morphological measurements are unavailable.")
else:
    st.success("Segmentation pipeline completed successfully.")

col1, col2, col3 = st.columns(3)
with col1:
    show_bgr(result["original_image"], "Original fundus")
with col2:
    show_bgr(result["processed_image"], "Automatically extracted ONH region")
with col3:
    show_bgr(result["overlay"], "Full-resolution segmentation overlay")

col4, col5, col6 = st.columns(3)
with col4:
    st.image(result["roi_od"].astype("uint8") * 255, caption="Optic disc mask")
with col5:
    st.image(result["roi_oc"].astype("uint8") * 255, caption="Optic cup mask")
with col6:
    roi_overlay = RetinaAnalyzer.create_overlay(
        result["processed_image"], result["roi_od"], result["roi_oc"]
    )
    show_bgr(roi_overlay, "ROI segmentation overlay")

st.caption("Green contour: optic disc. Red contour: optic cup.")

st.divider()
st.header("Morphological measurements")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Vertical CDR", format_metric(result["vertical_cdr"]))
m2.metric("Horizontal CDR", format_metric(result["horizontal_cdr"]))
m3.metric("Area ratio", format_metric(result["area_ratio"]))
m4.metric("Processing time", f'{result["processing_time_ms"] / 1000:.2f} s')

for warning in result["warnings"]:
    st.warning(warning)

st.caption(
    "These are experimental morphological estimates. CDR alone cannot diagnose "
    "or rule out glaucoma. Successful processing does not guarantee an accurate "
    "segmentation."
)

st.divider()
st.header("Export results")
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
