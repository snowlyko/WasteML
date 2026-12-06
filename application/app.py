"""
Streamlit Web Application for AI-Based Waste Classification System.

Provides an upload-and-predict interface powered by EfficientNetV2-B0 transfer
learning with Test-Time Augmentation (TTA), configurable confidence thresholding,
and automated waste segregation guidance.
"""

import json
import os
import sys
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

# Inject project root into Python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.prediction import WastePredictor, WASTE_METADATA
from utils.preprocessing import CLASS_NAMES

METRICS_PATH = os.path.join(PROJECT_ROOT, "results", "evaluation_metrics.json")
SPLITS_PATH = os.path.join(PROJECT_ROOT, "dataset", "dataset_splits.json")

st.set_page_config(
    page_title="AI Waste Classification System",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for clean presentation
st.markdown(
    """
<style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.2rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border-radius: 10px;
        padding: 16px;
        border: 1px solid #E2E8F0;
        margin-bottom: 12px;
    }
    .pred-badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 1.25rem;
        font-weight: bold;
        color: white;
        margin-bottom: 8px;
    }
    .info-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        color: #64748B;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_waste_predictor() -> WastePredictor:
    """Cached singleton instance of the trained WastePredictor."""
    return WastePredictor()


def load_eval_summary() -> dict:
    """Loads saved test evaluation metrics if available."""
    if os.path.isfile(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


@st.cache_data(show_spinner=False)
def load_sample_test_images() -> dict:
    """Returns one representative test image path per category from dataset_splits.json."""
    samples = {}
    if not os.path.isfile(SPLITS_PATH):
        return samples
    try:
        with open(SPLITS_PATH, "r", encoding="utf-8") as f:
            splits = json.load(f)
        for item in splits.get("test", []):
            lbl = item["label"]
            if lbl not in samples and os.path.isfile(item["path"]):
                samples[lbl] = item["path"]
            if len(samples) == len(CLASS_NAMES):
                break
    except Exception:
        pass
    return samples


def pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    """Converts a PIL Image (with EXIF orientation fixed) into an OpenCV BGR array."""
    oriented = ImageOps.exif_transpose(pil_img).convert("RGB")
    rgb_arr = np.array(oriented, dtype=np.uint8)
    return rgb_arr[:, :, ::-1].copy()


def render_prediction_panel(pred: dict) -> None:
    """Renders the classification badge, segregation advice, and probability bars."""
    st.markdown(
        f"""
    <div class="metric-card">
        <div class="info-label">Identified Waste Category</div>
        <div class="pred-badge" style="background-color: {pred.get('badge_color', '#2E86C1')};">
            {pred.get('class_name', 'Unknown')}
        </div>
        <div style="font-size: 1.1rem; color: #1E293B;">
            Confidence: <strong>{pred.get('confidence_pct', '0.0%')}</strong>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.progress(float(min(max(pred.get("confidence", 0.0), 0.0), 1.0)))

    st.markdown(
        f"""
    <div class="metric-card">
        <div class="info-label">Segregation & Recycling Advice</div>
        <div style="margin-top: 6px; font-size: 0.95rem; line-height: 1.45;">
            <p><strong>Recommended Bin:</strong> {pred.get('bin_color', 'N/A')}</p>
            <p><strong>Recyclable Status:</strong> {pred.get('recyclable', 'N/A')}</p>
            <p><strong>Action:</strong> {pred.get('recommendation', 'N/A')}</p>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Category Probabilities")
    probs = pred.get("all_probabilities", {})
    if probs:
        sorted_probs = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        for cls_name, p in sorted_probs:
            col_name, col_bar, col_pct = st.columns([0.30, 0.52, 0.18])
            with col_name:
                st.write(f"**{cls_name.capitalize()}**")
            with col_bar:
                st.progress(float(min(max(p, 0.0), 1.0)))
            with col_pct:
                st.write(f"{p * 100:.1f}%")


def main():
    st.markdown('<div class="main-title">♻️ AI-Based Waste Classification System</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Upload a waste item photo for instant deep learning classification (EfficientNetV2-B0) & automated segregation guidance</div>',
        unsafe_allow_html=True,
    )

    with st.spinner("Loading AI classification model..."):
        predictor = get_waste_predictor()

    # Sidebar controls
    st.sidebar.header("⚙️ Prediction Settings")

    conf_threshold = (
        st.sidebar.slider(
            "Confidence Threshold (%):",
            min_value=30,
            max_value=90,
            value=50,
            step=5,
            help="Predictions below this confidence percentage are flagged as uncertain.",
        )
        / 100.0
    )

    use_tta = st.sidebar.checkbox(
        "Enable Test-Time Augmentation (2x TTA)",
        value=True,
        help="Evaluates both original and horizontally flipped views and averages probabilities for higher accuracy.",
    )

    eval_summary = load_eval_summary()
    if eval_summary:
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 📈 Model Benchmark")
        acc = eval_summary.get("tta_accuracy", eval_summary.get("overall_accuracy", 0.0))
        f1 = eval_summary.get("tta_macro_f1", eval_summary.get("macro_avg_f1", 0.0))
        n_test = eval_summary.get("total_test_samples", 0)
        st.sidebar.metric("Test Set Accuracy", f"{acc * 100:.2f}%")
        st.sidebar.metric("Macro F1-Score", f"{f1 * 100:.2f}%")
        st.sidebar.caption(f"Evaluated on {n_test:,} unseen test images")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📋 Waste Categories & Bins")
    for cls in CLASS_NAMES:
        meta = WASTE_METADATA.get(cls, {})
        st.sidebar.markdown(f"- **{cls.capitalize()}** — `{meta.get('bin_color', 'Recycle')}`")

    # Main layout
    col_left, col_right = st.columns([1.05, 0.95], gap="large")

    selected_pil = None
    image_caption = ""

    with col_left:
        st.markdown("### 📤 Upload Waste Image")
        uploaded_file = st.file_uploader(
            "Choose an image file (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )

        if uploaded_file is not None:
            selected_pil = Image.open(uploaded_file)
            image_caption = f"Uploaded: {uploaded_file.name} ({selected_pil.width}x{selected_pil.height})"
        else:
            samples = load_sample_test_images()
            if samples:
                with st.expander("Or test with a sample unseen test-set image"):
                    sample_choice = st.selectbox(
                        "Pick a sample category:",
                        ["-- Select a sample --"] + [c.capitalize() for c in sorted(samples.keys())],
                    )
                    if sample_choice != "-- Select a sample --":
                        sample_path = samples[sample_choice.lower()]
                        selected_pil = Image.open(sample_path)
                        image_caption = f"Sample Test Image ({sample_choice}) — {os.path.basename(sample_path)}"

        if selected_pil is not None:
            st.image(ImageOps.exif_transpose(selected_pil), caption=image_caption, use_column_width=True)
        else:
            st.info("Upload an image of cardboard, glass, metal, paper, plastic, or general trash above to classify it.")

    with col_right:
        st.markdown("### 📊 Classification & Segregation")
        if selected_pil is not None:
            img_bgr = pil_to_bgr(selected_pil)
            with st.spinner("Analyzing image..."):
                pred = predictor.predict(img_bgr, confidence_threshold=conf_threshold, use_tta=use_tta)
            render_prediction_panel(pred)
        else:
            render_prediction_panel(
                {
                    "class_name": "Awaiting Image",
                    "confidence": 0.0,
                    "confidence_pct": "0.0%",
                    "is_confident": False,
                    "recommendation": "Upload a waste image on the left to receive its classification and disposal guidance.",
                    "badge_color": "#94A3B8",
                    "recyclable": "N/A",
                    "bin_color": "N/A",
                    "all_probabilities": {cls: 0.0 for cls in CLASS_NAMES},
                }
            )


if __name__ == "__main__":
    main()
