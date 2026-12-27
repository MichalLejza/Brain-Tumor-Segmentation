# Brain Tumor Segmentation in MRI with U-Net

![Python](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c)
![Tests](https://img.shields.io/badge/tests-305%20passing-brightgreen)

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

In `config.yaml`, set `data_path` to the folder that holds the data. All other data paths in the file are relative to it, so the defaults work if you keep the layout described in [Data](#data).

The remaining steps are done by calling functions of the `segmentation` package from your own script or notebook. Start each one by loading the config with `load_config` from `segmentation.config`; it holds the paths and settings that the other functions need.

### 3. Prepare the dataset

Run these functions from `segmentation.data.preprocessing` once, in this order:

| Step | Function | What it does | Run on |
|---|---|---|---|
| 1 | `split_dataset` | Copies the downloaded cases into train, val and test. All scans of a patient stay in one split. | BraTS download |
| 2 | `filter_damaged_photos` | Finds patients with abnormally high intensities, which indicate a damaged scan. | Raw data |
| 3 | `prepare_dataset` | Converts the NIfTI volumes into one `.npy` file per slice. | Raw data |
| 4 | `filter_data_black` | Removes completely black slices, keeping one per patient. | Train and val |
| 5 | `filter_no_tumor_photos` | Removes a share of the tumor-free slices, so training isn't dominated by easy background. | Train only |

Good to know:

- **Split sizes:** this project uses 1200 training, 200 validation and 50 test cases. BraTS 2025 is the main source, and BraTS 2023 only tops up the training set.
- **Damaged scans:** by default, `filter_damaged_photos` only prints a report. Check it first, then run the function again with `dry_run=False` to delete the listed folders. This project uses a 99th percentile threshold of 12000.
- **Tumor-free slices:** you choose which share to keep, depending on how much of the slice is brain. This project keeps 70% for slices with up to 5% brain, 80% up to 15%, 90% up to 35%, and all slices above that.
- **Test set:** don't filter it. Evaluation needs every slice of a patient.

To check the result, `print_data_stats` prints the number of patients, slices and labels in each split. `create_samples` copies a few random patients into a smaller dataset for quick experiments.

### 4. Train

1. **Set up the experiment** in `config.yaml`: model, loss, optimizer, scheduler, metrics and number of epochs. See [Configuration](#configuration).
2. **Create the data loaders** with `DataHandler` from `segmentation.data`, one for the train split and one for val.
3. **Build the training objects** from the config. Each function reads its own section:

   | Function | Import from | Config section |
   |---|---|---|
   | `build_model` | `segmentation.models` | `model`, `activation` |
   | `build_metrics` | `segmentation.metrics` | `train_metrics`, `val_metrics` |
   | `build_loss` | `segmentation.training` | `loss` |
   | `build_optimizer` | `segmentation.training` | `optimizer` |
   | `build_scheduler` | `segmentation.training` | `scheduler` |

4. **Start training** with `fit` from `segmentation.training`. Pass it the objects above, the values from the `training` section, a name for the experiment and the folder to save it in.

Each run creates its own experiment folder:

```
data/U-NET-SILU/
  metrics/epoch_N.json       # train/val loss and metrics per epoch
  weights/epoch_N.pt         # model weights (state_dict)
  weights/best.pt
  checkpoints/epoch_N.pt     # model, optimizer, scheduler and AMP state
  checkpoints/best.pt
```

To continue an interrupted run, call `resume_fit` instead of `fit` with the same experiment name and folder. It picks up from the latest checkpoint.

To plot the training curves, read the saved metrics with `load_data` from `segmentation.training` and pass them to `plot_run_comparison` from `segmentation.visualization`.

### 5. Evaluate

1. **Load the trained model** with `load_model` from `segmentation.models`, giving it the path to `weights/best.pt`. The `model` and `activation` sections of the config must match the ones used in training.
2. **Create a `Predictor`** from `segmentation.inference` with the model, the test transforms (`Transforms` from `segmentation.data`) and a device, such as `cuda` or `cpu`.
3. **Run `evaluate_patients`** from `segmentation.inference` on the patient folders of the test split. It returns the Dice for WT, TC and ET per patient, and the mean over all patients.

To see the predictions, `visualize_series` from `segmentation.visualization` saves an image for every slice of a patient, with the scan, the ground truth and the prediction side by side.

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
│   ├── brats/                   # Dataset facts: labels, regions, modalities, file names
│   ├── config/                  # YAML parsing, validation, typed schema
│   ├── data/
│   │   ├── loading/             # Slice/mask pairs, indexer, dataset, data loaders
│   │   ├── transforms/          # Augmentations and the transform pipeline
│   │   └── preprocessing/       # Split, filtering, NIfTI to slices
│   ├── models/                  # Building a model and loading its weights
│   │   └── unet/                # U-Net: layers, blocks, encoder, decoder
│   ├── metrics/                 # Pixel metrics, HD95, BraTS region Dice
│   ├── training/
│   │   ├── losses/              # Dice, Focal and combined loss
│   │   ├── optimization/        # Optimizers and learning-rate schedulers
│   │   ├── loop/                # Training loop, validation, resuming
│   │   └── experiment/          # Weights, checkpoints, training history
│   ├── inference/               # Prediction, mask overlays, patient-level evaluation
│   └── visualization/           # Training curves and figures
├── tests/segmentation/          # Pytest suite (CPU only, no data needed)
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
