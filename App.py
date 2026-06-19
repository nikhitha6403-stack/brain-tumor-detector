"""
Brain Tumor Detector — Streamlit App
======================================
Run with:   streamlit run app.py
"""

import os
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
import cv2

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Brain Tumor Detector",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .result-tumor    { background:#fff0f0; border:2px solid #ff4b4b; border-radius:10px; padding:20px; text-align:center; }
    .result-notumor  { background:#f0fff4; border:2px solid #21c55d; border-radius:10px; padding:20px; text-align:center; }
    .result-title    { font-size:28px; font-weight:700; margin-bottom:6px; }
    .result-conf     { font-size:16px; color:#555; }
    .metric-box      { background:#f8f9fa; border-radius:8px; padding:12px; text-align:center; }
</style>
""", unsafe_allow_html=True)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "brain_tumor_model.h5")
IMG_SIZE   = 224


# ── Load model (cached) ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return tf.keras.models.load_model(MODEL_PATH)


def preprocess(pil_image: Image.Image) -> np.ndarray:
    img = np.array(pil_image.convert("RGB"))
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32) / 255.0
    return np.expand_dims(img, axis=0)   # (1, 224, 224, 3)


def get_confidence_label(conf: float) -> str:
    if conf >= 0.90:
        return "Very high confidence"
    elif conf >= 0.75:
        return "High confidence"
    elif conf >= 0.60:
        return "Moderate confidence"
    else:
        return "Low confidence — consider re-testing"


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/5/55/Emblem_of_India.svg/240px-Emblem_of_India.svg.png",
             width=60)
    st.title("🧠 Brain Tumor Detector")
    st.markdown("---")

    st.markdown("### About")
    st.info(
        "This tool uses a **VGG16 deep learning model** trained on MRI scans "
        "to detect the presence of brain tumors."
    )

    st.markdown("### How to use")
    st.markdown("""
1. Upload an MRI scan (JPG / PNG)
2. Wait for the model to analyse
3. View the prediction and confidence score
""")

    st.markdown("### Model info")
    model_exists = os.path.exists(MODEL_PATH)
    if model_exists:
        size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
        st.success(f"Model loaded ✓  ({size_mb:.1f} MB)")
    else:
        st.error("Model not found. Run `python model/train.py` first.")

    st.markdown("---")
    st.caption("⚠️ For educational purposes only. Not a medical device.")


# ── Main area ─────────────────────────────────────────────────────────────────
st.title("🧠 Brain Tumor Detection from MRI")
st.markdown("Upload a brain MRI scan and the model will classify it as **Tumor** or **No Tumor**.")
st.markdown("---")

model = load_model()

if model is None:
    st.error(
        "**Model not found.**  \n"
        "Please train the model first:\n"
        "```\npython model/train.py\n```"
    )
    st.stop()

# ── File uploader ─────────────────────────────────────────────────────────────
col_upload, col_result = st.columns([1, 1], gap="large")

with col_upload:
    st.subheader("Upload MRI Image")
    uploaded_file = st.file_uploader(
        "Choose a brain MRI scan",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG, PNG",
    )

    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded MRI scan", use_column_width=True)

        st.markdown("**Image details**")
        w, h = image.size
        st.markdown(f"- Size: {w} × {h} px")
        st.markdown(f"- Mode: {image.mode}")
        st.markdown(f"- File: {uploaded_file.name}")

with col_result:
    if uploaded_file:
        st.subheader("Analysis Result")

        with st.spinner("Analysing MRI scan ..."):
            img_array  = preprocess(image)
            raw_score  = float(model.predict(img_array, verbose=0)[0][0])

        is_tumor   = raw_score > 0.5
        confidence = raw_score if is_tumor else 1.0 - raw_score
        conf_label = get_confidence_label(confidence)

        # ── Result card ───────────────────────────────────────────────────────
        if is_tumor:
            st.markdown(f"""
<div class="result-tumor">
  <div class="result-title">⚠️ Tumor Detected</div>
  <div class="result-conf">{conf_label} &nbsp;·&nbsp; {confidence:.1%}</div>
</div>
""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
<div class="result-notumor">
  <div class="result-title">✅ No Tumor Detected</div>
  <div class="result-conf">{conf_label} &nbsp;·&nbsp; {confidence:.1%}</div>
</div>
""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Metrics ───────────────────────────────────────────────────────────
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Raw score",  f"{raw_score:.4f}")
        with m2:
            st.metric("Confidence", f"{confidence:.1%}")
        with m3:
            st.metric("Prediction", "Tumor" if is_tumor else "No Tumor")

        # ── Confidence bar ────────────────────────────────────────────────────
        st.markdown("**Confidence level**")
        bar_color = "#ff4b4b" if is_tumor else "#21c55d"
        st.progress(confidence)

        # ── Probability breakdown ─────────────────────────────────────────────
        st.markdown("**Probability breakdown**")
        prob_tumor    = raw_score
        prob_no_tumor = 1.0 - raw_score

        st.markdown(f"🔴 Tumor:    `{prob_tumor:.1%}`")
        st.progress(prob_tumor)
        st.markdown(f"🟢 No Tumor: `{prob_no_tumor:.1%}`")
        st.progress(prob_no_tumor)

        # ── Disclaimer ────────────────────────────────────────────────────────
        st.info(
            "**Disclaimer:** This prediction is generated by an AI model "
            "and must NOT be used as a medical diagnosis. "
            "Always consult a qualified medical professional."
        )

    else:
        st.info("👈 Upload an MRI image on the left to get started.")

        # ── Sample image guidance ─────────────────────────────────────────────
        st.markdown("### What kind of image to upload?")
        st.markdown("""
- Brain MRI scan (axial/coronal/sagittal view)
- Clear, well-lit scan (not a photo of a screen)
- JPG or PNG format
- Any size (will be resized to 224×224 internally)
""")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#888; font-size:12px;'>"
    "Brain Tumor Detector · Built with Python, TensorFlow, OpenCV & Streamlit · "
    "For educational purposes only"
    "</div>",
    unsafe_allow_html=True,
)