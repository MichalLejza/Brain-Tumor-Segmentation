import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import streamlit as st
import base64
from PIL import Image
import io
from src.dashboard.utils.api_client import get_patients, get_patient_slices, predict_slice

st.set_page_config(page_title="Predict", page_icon="🔬", layout="wide")
st.title("🔬 Single Slice Prediction")
st.markdown("Run U-Net segmentation on a single MRI slice.")

# Legenda kolorów
st.markdown("""
### Segmentation classes
| Class | Color | Description |
|-------|-------|-------------|
| Background | ⬛ Black | Healthy tissue / background |
| Class 1 | 🟢 Green | Non-enhancing tumor core |
| Class 2 | 🟡 Yellow | Peritumoral edema |
| Class 3 | 🔴 Red | Enhancing tumor |
""")

st.divider()

# Pobierz listę pacjentów
try:
    patients = get_patients()
except RuntimeError as e:
    st.error(f"❌ {e}")
    st.stop()

# Wybór pacjenta i slice'a
col1, col2 = st.columns(2)
with col1:
    patient_id = st.selectbox("Select patient", patients)

try:
    total_slices = get_patient_slices(patient_id)
except RuntimeError as e:
    st.error(f"❌ {e}")
    st.stop()

with col2:
    slice_idx = st.slider("Slice index", 0, total_slices - 1, total_slices // 2)

# Predykcja
if st.button("🔬 Run Prediction", type="primary"):
    try:
        with st.spinner("Running U-Net inference..."):
            result = predict_slice(patient_id, slice_idx)
        st.session_state["predict_result"] = result
    except RuntimeError as e:
        st.error(f"❌ {e}")
        st.stop()

if "predict_result" in st.session_state:
    result = st.session_state["predict_result"]

    st.success(f"✅ Done! DICE score: **{result['dice_score']:.4f}**")
    st.divider()

    def decode_img(b64: str) -> Image.Image:
        return Image.open(io.BytesIO(base64.b64decode(b64)))

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Original slice")
        st.image(decode_img(result["slice_base64"]), width="stretch")

    with col2:
        st.subheader("Ground truth")
        st.image(decode_img(result["gt_overlay_base64"]), width="stretch")

    with col3:
        st.subheader("Prediction")
        st.image(decode_img(result["prediction_overlay_base64"]), width="stretch")