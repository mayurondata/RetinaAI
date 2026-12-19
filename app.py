
import hashlib
import json

from pathlib import Path

import cv2
import torch
import streamlit as st

from retinaai.model_loader import create_analyzer
from retinaai.quality_checks import decode_image


ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "mobilenetv2_unet.pth"
DEMO_PATH = ROOT / "assets" / "demo_fundus.png"


st.set_page_config(
    page_title="RetinaAI",
    page_icon="👁️",
    layout="wide"
)


@st.cache_resource
def get_analyzer():

    torch.set_num_threads(2)

    return create_analyzer(
        checkpoint_path=MODEL_PATH,
        device="cpu"
    )


def show_bgr(image, caption):

    st.image(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        caption=caption
    )


st.title("RetinaAI")
st.caption("Automated optic disc and optic cup segmentation")

st.info(
    "Research and educational use only. "
    "This application is not clinically validated "
    "and must not be used for medical diagnosis."
)


# Sidebar
with st.sidebar:

    st.header("Model information")

    st.write("Architecture: MobileNetV2 U-Net")
    st.write("Parameters: 4.14 million")
    st.write("Model size: 16.04 MiB")
    st.write("Inference device: CPU")

    st.divider()

    st.subheader("Drishti-GS test results")

    st.metric("Optic Disc Dice", "96.79%")
    st.metric("Optic Cup Dice", "89.57%")
    st.metric("Mean Dice", "93.18%")
    st.metric("Vertical CDR MAE", "0.04743")

    st.caption(
        "Aggregate results on 51 test images, "
        "not confidence scores for the current image."
    )


# Input selection
source = st.radio(
    "Image source",
    ["Demo image", "Upload image"],
    horizontal=True
)

data = None

if source == "Demo image":

    if DEMO_PATH.exists():
        data = DEMO_PATH.read_bytes()

else:

    st.caption(
        "Use only authorized, de-identified research "
        "retinal fundus images."
    )

    consent = st.checkbox(
        "I confirm that this is an authorized "
        "research fundus image."
    )

    uploaded = st.file_uploader(
        "Upload retinal fundus image",
        type=["jpg", "jpeg", "png"],
        max_upload_size=15,
        disabled=not consent
    )

    if consent and uploaded is not None:
        data = uploaded.getvalue()


if data is None:

    st.session_state.pop("analysis", None)
    st.session_state.pop("image_key", None)

    st.stop()


image_key = hashlib.sha256(data).hexdigest()

# Prevent results from a previous image being displayed
if st.session_state.get("image_key") != image_key:

    st.session_state.pop("analysis", None)

    st.session_state["image_key"] = image_key


try:

    image = decode_image(data)

except ValueError as error:

    st.error(str(error))
    st.stop()


st.subheader("Input image")

show_bgr(image, "Original retinal fundus image")


if st.button(
    "Analyze retinal image",
    type="primary"
):

    st.session_state.pop("analysis", None)

    try:

        with st.spinner("Analyzing retinal image..."):

            analyzer = get_analyzer()

            result = analyzer.predict(image)

            st.session_state["analysis"] = result

    except Exception:

        st.error(
            "Analysis failed. Verify the input image "
            "and application configuration."
        )

        st.stop()


result = st.session_state.get("analysis")

if result is None:
    st.stop()


# Inference results
st.divider()
st.header("Segmentation results")

if result["status"] != "success":

    st.warning(
        "Segmentation needs review. "
        "Morphological measurements are unavailable."
    )

else:

    st.success(
        "Segmentation pipeline completed successfully."
    )


col1, col2, col3 = st.columns(3)

with col1:
    show_bgr(
        result["original_image"],
        "Original fundus"
    )

with col2:
    show_bgr(
        result["processed_image"],
        "Automatically extracted ONH region"
    )

with col3:
    show_bgr(
        result["overlay"],
        "Full-resolution segmentation overlay"
    )


col4, col5, col6 = st.columns(3)

with col4:
    st.image(
        result["roi_od"].astype("uint8") * 255,
        caption="Optic disc mask"
    )

with col5:
    st.image(
        result["roi_oc"].astype("uint8") * 255,
        caption="Optic cup mask"
    )

with col6:

    roi_overlay = get_analyzer().create_overlay(
        result["processed_image"],
        result["roi_od"],
        result["roi_oc"]
    )

    show_bgr(
        roi_overlay,
        "ROI segmentation overlay"
    )


st.caption(
    "Green contour: optic disc. Red contour: optic cup."
)


# Morphological measurements
st.divider()
st.header("Morphological measurements")


def format_metric(value):

    return (
        f"{value:.4f}"
        if value is not None
        else "Unavailable"
    )


m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Vertical CDR",
    format_metric(result["vertical_cdr"])
)

m2.metric(
    "Horizontal CDR",
    format_metric(result["horizontal_cdr"])
)

m3.metric(
    "Area ratio",
    format_metric(result["area_ratio"])
)

m4.metric(
    "Processing time",
    f'{result["processing_time_ms"] / 1000:.2f} s'
)


for warning in result["warnings"]:
    st.warning(warning)


st.caption(
    "These are experimental morphological estimates. "
    "CDR alone cannot diagnose or rule out glaucoma. "
    "Successful processing does not guarantee "
    "an accurate segmentation."
)


# Downloadable research results
st.divider()
st.header("Export results")


def encode_png(image):

    success, encoded = cv2.imencode(".png", image)

    if not success:
        raise RuntimeError("PNG encoding failed.")

    return encoded.tobytes()


report = {
    "model": result["model"],
    "status": result["status"],
    "vertical_cdr": result["vertical_cdr"],
    "horizontal_cdr": result["horizontal_cdr"],
    "area_ratio": result["area_ratio"],
    "processing_time_ms": result["processing_time_ms"],
    "warnings": result["warnings"],
    "research_only": True
}


d1, d2, d3, d4 = st.columns(4)

d1.download_button(
    "Download overlay",
    encode_png(result["overlay"]),
    file_name="retinaai_overlay.png",
    mime="image/png"
)

d2.download_button(
    "Download OD mask",
    encode_png(
        result["od_mask"].astype("uint8") * 255
    ),
    file_name="optic_disc.png",
    mime="image/png"
)

d3.download_button(
    "Download OC mask",
    encode_png(
        result["oc_mask"].astype("uint8") * 255
    ),
    file_name="optic_cup.png",
    mime="image/png"
)

d4.download_button(
    "Download measurements",
    json.dumps(report, indent=4, allow_nan=False),
    file_name="retinaai_measurements.json",
    mime="application/json"
)

st.caption(
    "RetinaAI V1 | Research prototype"
)
