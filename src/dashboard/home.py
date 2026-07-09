import streamlit as st

st.set_page_config(
    page_title="Brain MRI Segmentation",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Brain MRI Semantic Segmentation")
st.subheader("Bachelor's Thesis — U-Net for Glioma Segmentation")

st.markdown("""
## Overview

This project implements **semantic segmentation** of brain tumors in MRI scans
using a **U-Net** architecture trained on the **BraTS dataset**.

The goal is to automatically detect and segment gliomas (grade 3 and 4 brain tumors)
from multi-modal MRI images, producing pixel-level segmentation masks.

---

## Dataset — BraTS

The **Brain Tumor Segmentation (BraTS)** dataset contains multi-institutional
pre-operative MRI scans of glioma patients. Each patient has four MRI modalities:

| Modality | Description |
|----------|-------------|
| T1n | Native T1-weighted |
| T1c | Post-contrast T1-weighted |
| T2w | T2-weighted |
| T2f | T2-FLAIR |

Each voxel is labeled as one of four classes:

| Class | Label | Color |
|-------|-------|-------|
| Background | 0 | — |
| Non-enhancing tumor core | 1 | 🟢 Green |
| Peritumoral edema | 2 | 🟡 Yellow |
| Enhancing tumor | 3 | 🔴 Red |

---

## Model — U-Net

The **U-Net** architecture was originally proposed for biomedical image segmentation.
It consists of:

- **Encoder** — extracts hierarchical features while reducing spatial resolution
- **Bottleneck** — processes the deepest features
- **Decoder** — reconstructs high-resolution segmentation maps using skip connections

### Training details

| Parameter | Value |
|-----------|-------|
| Input size | 224 × 224 |
| Input channels | 4 (MRI modalities) |
| Output classes | 4 |
| Activation | SiLU |
| Optimizer | Adam (lr=0.0001) |
| Loss | Combined Dice + Focal |
| Epochs | 50 |

---

## Results

The best model (SiLU activation) achieved:

| Metric | Value |
|--------|-------|
| Dice Score | > 0.95 |
| HD95 | < 10 px |

---

## Navigation

Use the sidebar to explore the project:

- **📊 Dataset** — browse patient MRI slices and ground truth masks
- **🔬 Predict** — run segmentation on a single slice
- **🎬 Patient** — run segmentation for all slices of a patient
""")

st.sidebar.success("Select a page above.")