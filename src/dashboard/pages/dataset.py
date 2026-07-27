import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import streamlit as st
import base64
from PIL import Image
import io
from src.dashboard.utils.api_client import get_patients, get_patient_slices, get_slice

st.set_page_config(page_title="Dataset", page_icon="📊", layout="wide")
st.title("📊 Dataset Explorer")
st.markdown("Browse MRI slices and ground truth masks from the BraTS test set.")

# Pobierz listę pacjentów
try:
    patients = get_patients()
except RuntimeError as e:
    st.error(f"❌ {e}")
    st.stop()

# Wybór pacjenta
patient_id = st.selectbox("Select patient", patients)

# Liczba slice'ów
try:
    total_slices = get_patient_slices(patient_id)
except RuntimeError as e:
    st.error(f"❌ {e}")
    st.stop()

st.caption(f"Patient {patient_id} — {total_slices} slices available")

# Suwak
slice_idx = st.slider("Slice index", 0, total_slices - 1, total_slices // 2)

# Pobierz i wyświetl slice
try:
    with st.spinner("Loading slice..."):
        slice_b64 = get_slice(patient_id, slice_idx)
    img_bytes = base64.b64decode(slice_b64)
    img = Image.open(io.BytesIO(img_bytes))
    st.image(img, caption=f"Patient {patient_id} — Slice {slice_idx} (T2w modality)", width="stretch")
except RuntimeError as e:
    st.error(f"❌ {e}")
    st.stop()

st.markdown("""
---
**Note:** The image shows the **T2w (T2-weighted)** modality, channel index 2 of the 4-channel MRI volume.
Each patient has 4 modalities: T1n, T1c, T2w, T2f.
""")