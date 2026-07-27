import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))


import streamlit as st
import base64
from PIL import Image
import io
import time
from src.dashboard.utils.api_client import get_patients, predict_patient

st.set_page_config(page_title="Patient", page_icon="🎬", layout="wide")
st.title("🎬 Full Patient Inference")
st.markdown("Run U-Net segmentation for all slices of a patient.")

# Pobierz listę pacjentów
try:
    patients = get_patients()
except RuntimeError as e:
    st.error(f"❌ {e}")
    st.stop()

patient_id = st.selectbox("Select patient", patients)

def decode_img(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64)))

if st.button("🚀 Run Full Inference", type="primary"):
    try:
        with st.spinner("Running inference on all slices... this may take a while."):
            data = predict_patient(patient_id)
        st.session_state["patient_results"] = data["results"]
        st.session_state["patient_id"] = patient_id
    except RuntimeError as e:
        st.error(f"❌ {e}")
        st.stop()

if "patient_results" in st.session_state:
    results = st.session_state["patient_results"]
    total = len(results)
    pid = st.session_state["patient_id"]

    st.success(f"✅ Patient {pid} — {total} slices processed.")
    st.divider()

    # Animacja
    if st.button("▶️ Play animation"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.caption("Original")
            ph_orig = st.empty()
        with col2:
            st.caption("Ground truth")
            ph_gt = st.empty()
        with col3:
            st.caption("Prediction")
            ph_pred = st.empty()

        for r in results:
            ph_orig.image(decode_img(r["slice_base64"]), width="stretch")
            ph_gt.image(decode_img(r["gt_overlay_base64"]), width="stretch")
            ph_pred.image(decode_img(r["prediction_overlay_base64"]), width="stretch")
            time.sleep(0.1)

    st.divider()

    # Eksploracja sliderem
    st.subheader("🔍 Explore slices")
    slice_idx = st.slider("Slice index", 0, total - 1, 0)
    r = results[slice_idx]

    avg_dice = sum(x["dice_score"] for x in results) / total
    col_m1, col_m2 = st.columns(2)
    col_m1.metric("Average DICE", f"{avg_dice:.4f}")
    col_m2.metric("Current slice DICE", f"{r['dice_score']:.4f}")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.caption("Original")
        st.image(decode_img(r["slice_base64"]), width="stretch")
    with col2:
        st.caption("Ground truth")
        st.image(decode_img(r["gt_overlay_base64"]), width="stretch")
    with col3:
        st.caption("Prediction")
        st.image(decode_img(r["prediction_overlay_base64"]), width="stretch")