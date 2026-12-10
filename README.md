# Brain Tumor Segmentation in MRI with U-Net

![Python](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c)
![Tests](https://img.shields.io/badge/tests-302%20passing-brightgreen)

This is a complete PyTorch pipeline for semantic segmentation of gliomas in multi-modal brain MRI. It takes raw BraTS NIfTI volumes, trains a 2D U-Net and produces patient-level, BraTS-style evaluation. It began as my bachelor's thesis and is now maintained as a standalone project.

<img src="data/photos/qualitative_grid.png" alt="Qualitative results: MRI slices, ground truth and predictions" width="750">

---

## Table of contents

- [Results](#results)
- [How it works](#how-it-works)
- [Data](#data)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Limitations](#limitations)
- [References](#references)

---

## Results

Three U-Nets were trained that differ only in the activation function (ReLU, SiLU and ELU); everything else follows the [training setup](#training-setup). Each run trained for 50 epochs and logged training and validation metrics after every epoch. The kept model (`best.pt`) is the epoch with the lowest validation loss.

The numbers below come from those logs, at the `best.pt` epoch of each run.

### Validation metrics at the best checkpoint

Averages over the three tumor classes (NETC, edema, ET), without the background:

| Activation | Best epoch | Dice | IoU | Precision | Recall | HD95 (px) |
|---|---|---|---|---|---|---|
| ReLU | 47 | 0.912 | 0.884 | 0.945 | 0.925 | 16.4 |
| SiLU | 31 | 0.908 | 0.879 | 0.939 | 0.925 | 19.7 |
| ELU  | 44 | 0.911 | 0.882 | 0.944 | 0.924 | 16.7 |

Dice per class:

| Activation | NETC (1) | Edema (2) | ET (3) | Background (0) |
|---|---|---|---|---|
| ReLU | 0.918 | 0.886 | 0.934 | 0.999 |
| SiLU | 0.917 | 0.877 | 0.930 | 0.999 |
| ELU  | 0.918 | 0.882 | 0.933 | 0.999 |

<img src="data/photos/validation_curves.png" alt="Validation loss and per-class Dice over 50 epochs for the three runs" width="900">

**What the logs show:**

- **Edema is the hardest class.** It scores about 0.88 Dice and has the largest boundary error (HD95 23 to 29 px), which fits its diffuse, irregular border.
- **Training converges by about epoch 30.** After that, validation loss and Dice flatten out for all three runs, so the last 20 epochs add little.
- **No sign of overfitting.** Training Dice on the tumor classes (0.90) stays slightly below validation Dice, because the training data is augmented and has most tumor-free slices removed.
- **The activation function makes no practical difference.** All three runs stay within 0.004 Dice of each other, and their curves overlap from epoch 20 on. SiLU's higher HD95 comes from its checkpoint being picked earlier (epoch 31); by epoch 50 its edema HD95 drops to the level of the other two.

### How to read these numbers

The logged metrics monitor training; they are not a benchmark result:

- **Per slice, not per patient.** Metrics are computed on 2D slices and averaged over batches. A class absent from both the prediction and the ground truth counts as a perfect 1.0, which pushes the scores up, especially for NETC and ET, which are missing from many slices.
- **Pixel distances.** HD95 is measured in pixels on 224×224 slices.
- **ReLU's later best epoch.** The ReLU run was resumed several times, and the resume code at the time reset the best score. Its `best.pt` is therefore epoch 47 rather than its lowest-loss epoch (37). The two differ by less than 0.001 validation loss.

### Test set evaluation

Each `best.pt` was evaluated on the 50-patient test set the way BraTS scores submissions: Dice per tumor region (WT = labels {1, 2, 3}, TC = {1, 3}, ET = {3}) over each patient's whole volume, then averaged over patients:

| Activation | WT | TC | ET |
|---|---|---|---|
| ReLU | 0.902 | 0.865 | 0.815 |
| SiLU | 0.903 | 0.862 | 0.814 |
| ELU  | 0.899 | 0.868 | 0.818 |

Per-patient medians are higher, about 0.93 (WT), 0.93 (TC) and 0.88 (ET), and no patient scores below 0.5 on WT. The TC and ET means are pulled down by a few hard cases. One patient has no tumor core in the ground truth at all, so any predicted core voxel scores 0 under the BraTS rule. Another has an enhancing tumor of only 224 voxels.

Paired Wilcoxon tests over patients confirm the activation result: none of the 9 comparisons (3 model pairs × 3 regions) has p < 0.05.

**Not comparable to the official leaderboard.** The BraTS benchmark uses hidden test data at native resolution and lesion-wise metrics. Here, slices are resized to 224×224.

---

## How it works

### Model

<img src="data/photos/u-net-architecture.png" alt="U-Net architecture" width="650">

The model is a 2D U-Net ([Ronneberger et al., 2015](https://arxiv.org/abs/1505.04597)):

- **Input:** 4 MRI modalities stacked as channels, 224×224.
- **Output:** 4 class logits per pixel (background, necrotic/non-enhancing core, edema, enhancing tumor).
- **Encoder:** 4 stages with 64, 128, 256 and 512 channels. Each stage has two 3×3 convolutions with batch normalization, activation and dropout, followed by max pooling.
- **Bottleneck:** 1024 channels.
- **Decoder:** transposed convolutions for upsampling, with skip connections from the encoder.
- **Initialization:** He; Xavier and orthogonal are also available.

### Training setup

| Setting | Value |
|---|---|
| Loss | 0.6 · Dice + 0.4 · Focal (γ = 2) |
| Optimizer | Adam, lr 1e-4, weight decay 1e-4 |
| LR schedule | Cosine annealing down to 1e-6 |
| Batch size | 16, mixed precision (AMP) |
| Augmentation | Horizontal flip, rotation (±5°), Gaussian noise, blur, gamma, bias field |
| Normalization | Per-slice percentile clipping (0.5 / 99.5) and standardization |
| Hardware | Single NVIDIA RTX 4070 SUPER (12 GB) |

---

## Data

<img src="data/photos/Untitled.png" alt="The four MRI modalities" width="700">

The data comes from the [BraTS](https://www.synapse.org/brats) adult glioma challenge: the 2025 pre-treatment training set, topped up with BraTS 2023 cases. Each case contains four co-registered MRI modalities and an expert segmentation:

| File suffix | Modality | Model channel |
|---|---|---|
| `t1c` | T1 post-contrast | 0 |
| `t1n` | T1 native | 1 |
| `t2f` | T2-FLAIR | 2 |
| `t2w` | T2-weighted | 3 |
| `seg` | Segmentation labels | |

| Label | Meaning |
|---|---|
| 0 | Background |
| 1 | Necrotic / non-enhancing tumor core |
| 2 | Peritumoral edema |
| 3 | Enhancing tumor |

The MRI data is not part of this repository. Download it from the BraTS organizers.

**Raw layout:** one folder per case, with the modality as the last part of each file name:

```
raw/<split>/<case>/
  BraTS-GLI-00000-000-t1c.nii.gz
  BraTS-GLI-00000-000-t1n.nii.gz
  BraTS-GLI-00000-000-t2f.nii.gz
  BraTS-GLI-00000-000-t2w.nii.gz
  BraTS-GLI-00000-000-seg.nii.gz
```

**Processed layout:** one pair of NumPy files per axial slice:

```
processed/<split>/<case>/
  slice_000.npy    # (4, H, W) float32, channels t1c, t1n, t2f, t2w
  mask_000.npy     # (1, H, W) uint8, labels 0 to 3
  ...
```

---

## Getting started

### 1. Install

Python 3.12 or newer is required.

```bash
git clone <repository-url>
cd PracaInzynierska
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -e ".[dev]"            # package and pytest
# pip install -e ".[all]"          # also Jupyter
```

For GPU training, install a CUDA-enabled PyTorch build that matches your driver; see [pytorch.org](https://pytorch.org/get-started/locally/).

### 2. Point the config at your data

In `config.yaml`, set `data_path` to the folder that holds the data. All other paths are relative to it:

```yaml
data_path: '/path/to/MRI'
```

### 3. Prepare the dataset

```python
from pathlib import Path

from segmentation.config import load_config
from segmentation.data.preprocessing import (
    filter_damaged_photos,
    filter_data_black,
    filter_no_tumor_photos,
    prepare_dataset,
    split_dataset,
)

config = load_config("config.yaml")

# Patient-level split: no patient ends up in two splits
split_dataset(
    main_folder="/path/to/BraTS2025-GLI-PRE-Challenge-TrainingData",
    additional_folder="/path/to/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData",
    dest_path=config.raw_dirs.raw_dir,
    train_num=1200,
    val_num=200,
    test_num=50,
)

filter_damaged_photos(raw_dir=config.raw_dirs.raw_dir, threshold_p99=12000, dry_run=False)
prepare_dataset(raw_dir=config.raw_dirs.raw_dir, processed_dir=config.processed_dirs.raw_dir)

# Slice filtering applies to train and val only; test keeps every slice
for split_dir in (config.processed_dirs.train_dir, config.processed_dirs.val_dir):
    filter_data_black(split_path=Path(split_dir))
# Keep ratio of tumor-free slices, by the percentage of the slice covered by brain
filter_no_tumor_photos(
    split_path=Path(config.processed_dirs.train_dir),
    thresholds={
        (0, 5): 0.7, (5, 10): 0.8, (10, 15): 0.8, (15, 20): 0.9, (20, 25): 0.9, (25, 30): 0.9,
        (30, 35): 0.9, (35, 40): 1.0, (40, 45): 1.0, (45, 50): 1.0, (50, 100): 1.0,
    },
)
```

`filter_no_tumor_photos` thins out tumor-free training slices, mostly the edge slices that contain little brain, so the training set isn't dominated by easy background.

### 4. Train

```python
from segmentation.config import load_config
from segmentation.data import DataHandler
from segmentation.training import (
    build_loss,
    build_metrics,
    build_model,
    build_optimizer,
    build_scheduler,
    fit,
)

config = load_config("config.yaml")
train_loader = DataHandler(
    config.processed_dirs, config.dataset_percent, config.train_loader, config.train_transforms, "train"
).get_loader()
val_loader = DataHandler(
    config.processed_dirs, config.dataset_percent, config.val_loader, config.val_transforms, "val"
).get_loader()

model = build_model(config.model, config.activations)
optimizer = build_optimizer(model, config.optimizer)

fit(
    model=model,
    optimizer=optimizer,
    loss_function=build_loss(config.loss),
    train_metrics=build_metrics(config.metrics),
    val_metrics=build_metrics(config.val_metrics),
    device=config.training.device,
    train_loader=train_loader,
    val_loader=val_loader,
    epochs=config.training.epochs,
    scheduler=build_scheduler(optimizer, config.scheduler, config.training.epochs, len(train_loader)),
    mixed_precision=config.training.mixed_precision,
    experiment_name="U-NET-SILU",
    experiments_path="data",
    save_best_on=config.training.save_best_on,
    early_stopping=config.training.early_stopping,
    early_stopping_patience=config.training.early_stopping_patience,
)
```

Each run creates its own experiment folder:

```
data/U-NET-SILU/
  metrics/epoch_N.json       # train/val loss and metrics per epoch
  weights/epoch_N.pt         # model weights (state_dict)
  weights/best.pt
  checkpoints/epoch_N.pt     # model, optimizer, scheduler and AMP state
  checkpoints/best.pt
```

An interrupted run continues from its latest checkpoint with `resume_fit`, which takes the same arguments as `fit`.

### 5. Evaluate

```python
import os

from segmentation.config import load_config
from segmentation.inference import SegmentationInference
from segmentation.training import build_model

config = load_config("config.yaml")
inference = SegmentationInference(
    model=build_model(config.model, config.activations),
    model_path="data/U-NET-SILU/weights/best.pt",
    device="cuda",
    class_colors={},
    transform_list=config.test_transforms,
)

test_dir = config.processed_dirs.test_dir
patients = [os.path.join(test_dir, name) for name in sorted(os.listdir(test_dir))]
results = inference.evaluate_patients(patients)
print(results["mean"])             # {'WT': ..., 'TC': ..., 'ET': ...}
```

`inference.visualize_series(patient_path, save_dir)` saves image, ground-truth and prediction overlays for every slice of a patient.

---

## Configuration

`config.yaml` is parsed into typed dataclasses and validated up front. All problems are reported together in a single error, before training starts.

Each section keeps the parameters of every variant, and a `type` key selects the active one. Switching an experiment is therefore a one-word change:

```yaml
activation:
  encoder:
    type: "silu"            # relu | silu | elu
    types:
      relu: { inplace: true }
      silu: { inplace: true }
      elu:  { alpha: 1.0, inplace: true }
```

| Section | Options |
|---|---|
| `model` | Channel widths, initializer (he, xavier, orthogonal), normalization (batch, instance), dropout |
| `activation` | Encoder and decoder activations: relu, silu, elu |
| `loss` | dice, focal, combined |
| `optimizer` | adam, sgd, rmsprop |
| `scheduler` | cosine, one_cycle |
| `train_transform` and friends | Ordered list of transforms and their parameters per split |
| `train_metrics` / `val_metrics` | dice_score, iou_score, precision, recall, specificity, hd95 |
| `training` | Epochs, AMP, monitored metric, early stopping, device |

The metrics listed under `train_metrics` / `val_metrics` are computed per slice and include the background, so they read higher than the BraTS region Dice reported in [Results](#results). They are meant for monitoring training, not for reporting.

---

## Project structure

```
PracaInzynierska/
├── config.yaml                  # The single experiment configuration
├── pyproject.toml               # Package metadata and dependencies
├── src/segmentation/            # Installable package (import segmentation)
│   ├── config/                  # YAML loading, validation, typed schema
│   ├── data/                    # Dataset, indexer, data loaders, transforms
│   │   └── preprocessing/       # Split, filtering, NIfTI to slices
│   ├── models/                  # U-Net: blocks, encoder, decoder
│   ├── training/                # Training loop, validation, factories, experiment I/O
│   ├── losses.py                # Dice, Focal and combined loss
│   ├── metrics.py               # Dice, IoU, precision, recall, specificity, HD95, BraTS regions
│   ├── inference.py             # Prediction, overlays, patient-level evaluation
│   └── visualization/           # Training curves and figure helpers
├── tests/                       # Pytest suite (CPU only, no data needed)
├── notebooks/                   # Original thesis notebooks (pre-refactor imports)
└── data/photos/                 # Figures used in this README
```

---

## Testing

```bash
pytest              # full suite, about 5 s on CPU
pytest -rx          # also list known issues
```

The suite covers config validation, every transform, losses and metrics against hand-computed values, model shapes, the training loop on a tiny network, checkpointing and resuming, preprocessing on synthetic NIfTI files, inference and plotting. It needs neither the dataset nor a GPU.

Known but deliberately unfixed issues are recorded as `xfail(strict=True)` tests. Fixing one turns its test red until the marker is removed, so no known issue can be silently forgotten or silently fixed.

---

## References

- O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
- U. Baid et al. *The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification.* [arXiv:2107.02314](https://arxiv.org/abs/2107.02314)
- T.-Y. Lin et al. *Focal Loss for Dense Object Detection.* ICCV 2017. [arXiv:1708.02002](https://arxiv.org/abs/1708.02002)
- Data: [BraTS challenge](https://www.synapse.org/brats), adult glioma (GLI) task.
