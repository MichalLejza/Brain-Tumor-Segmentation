# MRI Brain Tumor Semantic Segmentation

This repository contains the implementation of my bachelor of science thesis focused on semantic 
segmentation of brain tumors in magnetic resonance imaging. The objective of the project is to design, implement, 
and evaluate a complete segmentation pipeline that produces pixel-level tumor masks from MRI inputs in a reproducible 
and experimentally controlled manner. Whole project is based on PyTorch framework
The model used is U-Net from 2015. It was selected due to its established effectiveness in medical image segmentation.
A key design principle of the project is separation of concerns. Each stage of the pipeline can be 
modified independently (e.g., augmentations, loss functions, activation functions, optimizers, 
learning-rate schedulers) without affecting the remaining components. As a result, the repository 
serves both as a research-oriented experimentation environment and as an engineering deliverable 
that supports reproducibility and transparent reporting within the thesis.

<img src="data/photos/qualitative_grid.png" alt="U-Net example" width="700">



---

## Key features

- **Config-driven pipeline** via `config.yaml` (paths, transforms, dataloaders, model, loss, optimizer, scheduler, training settings)
- **Dataset preparation utilities**: NIfTI volumes to per-slice NumPy (`slice_XXX.npy`, `mask_XXX.npy`)
- **Training utilities**: checkpoints, best-weight saving, epoch-level metrics saved to JSON
- **Metrics & losses** for segmentation: Dice, IoU, Precision/Recall/Specificity, HD95
- **Notebook-first workflow** for reproducibility, with Python modules under `src/`

---

## Project structure

```
PracaInzynierska/
├── config.yaml                  # single, unified configuration
├── requirements.txt
├── notebooks/                   # notebook that explain whole process
├── data/                        # experiment outputs (weights/metrics/checkpoints)
├── src/
│   ├── config/                  # YAML loader and dataclasses
│   ├── dataset_handler/         # indexer, dataset, transforms, DataLoader
│   ├── model/                   # U-Net implementation + losses/metrics
│   ├── prepare_dataset/         # raw NIfTI → processed slices, filtering, splits
│   ├── processes/               # builders + train/validate/inference logic
│   └── utils/                   # plotting/visualization helpers
└── tests/                       # pytest unit tests
```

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

## Data layout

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

## Configuration (`config.yaml`)

Open `config.yaml` and update **at minimum**:

- `data_path` — your local dataset root
- directory mappings under:
  - `raw_paths` (raw NIfTI split locations)
  - `processed_paths` (where processed slices live)

You can also tweak:

- **Transforms:** `train_transform`, `val_transform`, `test_transform`
- **Model:** channels, normalization, activation, dropout, initializer
- **Training:** epochs, mixed precision, early stopping, optimizer, scheduler

---

## Recommended workflow (notebooks)

Run notebooks from the `notebooks/` directory:

```bash
jupyter notebook
```

Suggested order:

1. `1_Config_File.ipynb` — validate config loading + inspect values  
2. `2_Data_Handlers.ipynb` — build DataHandlers / DataLoaders from config  
3. `3_Transforms.ipynb` — inspect transform pipeline behavior  
4. `4_U-Net.ipynb` — model structure exploration  
5. `7_Training_Model.ipynb` — training loop + saving runs  
6. `9_Validating_Model.ipynb` — validation metrics  
7. `11_Results.ipynb` — analysis / plots (if present)

> Some notebooks contain **absolute local paths** from the original development machine.  
> Replace them with paths relative to your project (e.g. `../config.yaml`) or your own local paths.

---


## Testing

Run unit tests with:

```bash
pytest -q
```

---

## Notes & common pitfalls

- If you get shape errors, ensure your processed slices are **(4, H, W)** and masks align per slice.
- If training is slow, reduce:
  - `batch_size`, `num_workers`, or image size in `Resize`
  - dataset fraction via `dataset_percent.train/val/test`
- If using Windows, you may need `num_workers=0` for DataLoaders depending on setup.

---

## License / citation

Private/thesis project by the repository author.  
If you plan to publish it, add a license file and (optionally) a citation section.