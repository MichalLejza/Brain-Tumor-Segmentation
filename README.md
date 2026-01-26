# MRI Brain Tumor Semantic Segmentation

This repository contains the implementation of my bachelor of science thesis focused on semantic 
segmentation of brain tumors in magnetic resonance imaging. The objective of the project is to design, implement, 
and evaluate a complete segmentation pipeline that produces pixel-level tumor masks from MRI inputs in a reproducible 
and experimentally controlled manner. Whole project is based on PyTorch framework
The model used is U-Net from 2015. It was selected due to its established effectiveness in medical image segmentation.


<img src="data/photos/qualitative_grid.png" alt="Results" width="700">


A key design principle of the project is separation of concerns. Each stage of the pipeline can be 
modified independently (e.g., augmentations, loss functions, activation functions, optimizers, 
learning-rate schedulers) without affecting the remaining components. As a result, the repository 
serves both as a research-oriented experimentation environment and as an engineering deliverable 
that supports reproducibility and transparent reporting within the thesis.


---

## Key features

- **Config-driven pipeline** via `config.yaml` (paths, transforms, dataloaders, model, loss, optimizer, 
scheduler, training settings)
- **Dataset preparation utilities**: NIfTI volumes to per-slice NumPy (`slice_XXX.npy`, `mask_XXX.npy`)
- **Training utilities**: checkpoints, best-weight saving, epoch-level metrics saved to JSON
- **Metrics & losses** for segmentation: Dice, IoU, Precision/Recall/Specificity, HD95
- **Notebook-first workflow** for reproducibility, with Python modules under `src/`

---

## Project structure

```
PracaInzynierska/
├── config.yaml                  # Project configration and parameters
├── requirements.txt
├── notebooks/                   # Notebook that explain whole process
├── data/                        # Experiment outputs and other data
├── src/
│   ├── config/                  # Handling and loading config file
│   ├── dataset_handler/         # Handling data, loaders and transforms
│   ├── model/
│   │   ├── core/                # Implementation of U-Net architecture
│   │   └── functional/          # Loss functions and metrics
│   ├── prepare_dataset/         # Preparing raw dataset, splitting, preprocessing
│   ├── processes/               # Builders and training/validation/inference process
│   └── utils/                   # Plotting/visualization helpers
└── tests/                       # Pytest unit tests
```

---

## U-Net

<img src="data/photos/u-net-architecture.png" alt="Model" width="700">

---

## Data

<img src="data/photos/Untitled.png" alt="Modalities" width="700">

### Raw data (NIfTI)

The dataset preparation tools assume **one folder per patient/case**, containing NIfTI files whose modality is encoded in the filename:

- Example: `BraTS-GLI-00000-000-t1n.nii.gz` → modality is `t1n` (the part after the last `-`)
- A segmentation file uses modality `seg`, e.g. `...-seg.nii.gz`

Common modalities in BraTS-like datasets include `t1n`, `t1c`, `t2w`, `t2f` (names can vary).

### Processed data (per-slice NumPy)

After preprocessing, each patient folder should look like:

```
processed/train/<patient_id>/
  slice_000.npy      # shape: (4, H, W), float32
  slice_001.npy
  ...
  mask_000.npy       # shape: (1, H, W) or (H, W) depending on the generator, uint8
  mask_001.npy
  ...
```

The `DatasetIndexer` pairs `slice_*.npy` with `mask_*.npy` by the shared numeric suffix.

---

## Environment setup

### 1) Create a virtual environment (recommended)

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows
.venv\Scripts\activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU training:** install a CUDA-enabled PyTorch build that matches your CUDA version.

---

## Testing

Run unit tests with:

```bash
pytest -q
```
