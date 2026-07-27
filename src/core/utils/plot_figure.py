
import numpy as np

from src.core.config import load_dataset_config
from src.core.config import load_model_config
from src.core.processes.inference import SegmentationInference
from src.core.processes.builders import build_model


import os
import re
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt


def load_figure(patient_path, number: int):
    """
    Load a single slice and its ground-truth mask from a patient directory.

    :param patient_path: Path to the patient folder containing ``slice_*.npy`` and ``mask_*.npy`` files.
    :param number: Index into the sorted list of slice/mask files.
    :return: Tuple ``(image, mask)`` as numpy arrays.
    """
    slices_files = sorted((f for f in os.listdir(patient_path) if f.startswith('slice_')))
    masks_files = sorted((f for f in os.listdir(patient_path) if f.startswith('mask_')))

    images = [np.load(os.path.join(patient_path, f)) for f in slices_files]
    gt_masks = [np.load(os.path.join(patient_path, f)) for f in masks_files]

    return images[number], gt_masks[number]


def make_grid_figure_from_npy_folder(
    folder: str,
    out_path: str = "qualitative_grid.png",
    slice_numbers: Optional[List[int]] = None,
    dpi: int = 300,
    figsize_per_cell: Tuple[float, float] = (3.2, 3.2),
    col_titles: Tuple[str, str, str, str] = ("Ground Truth", "ReLU", "SiLU", "ELU"),
    show_row_labels: bool = True,
    cmap: str = "gray",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> str:
    """
    Builds a nice grid figure from .npy files in `folder`.

    Expected filenames:
      - mask_<N>.npy
      - ReLU_<N>.npy
      - SiLU_<N>.npy
      - ELU_<N>.npy
    where <N> is an integer slice number.

    Each .npy is expected to contain an image already "ready to show" (e.g., MRI with overlay),
    typically 2D (H,W) or 3D (H,W,3) / (H,W,4).

    Grid layout:
      rows = slice numbers (sorted ascending, or restricted by `slice_numbers`)
      cols = Ground Truth | ReLU | SiLU | ELU

    Saves figure to `out_path` (PNG or PDF depending on extension) and returns the saved path.
    """
    folder = os.path.abspath(folder)
    if not os.path.isdir(folder):
        raise NotADirectoryError(f"Not a folder: {folder}")

    # Parse files
    # Supports exact tokens: mask, ReLU, SiLU, ELU + "_" + number + ".npy"
    pattern = re.compile(r"^(mask|ReLU|SiLU|ELU)_(\d+)\.npy$", re.IGNORECASE)

    found: Dict[int, Dict[str, str]] = {}  # slice_num -> {kind -> filepath}
    for fname in os.listdir(folder):
        m = pattern.match(fname)
        if not m:
            continue
        kind_raw, num_raw = m.group(1), m.group(2)
        num = int(num_raw)

        # Normalize kind capitalization
        kind = kind_raw
        if kind.lower() == "mask":
            kind = "mask"
        elif kind.lower() == "relu":
            kind = "ReLU"
        elif kind.lower() == "silu":
            kind = "SiLU"
        elif kind.lower() == "elu":
            kind = "ELU"

        found.setdefault(num, {})[kind] = os.path.join(folder, fname)

    if not found:
        raise FileNotFoundError(
            f"No matching .npy files found in {folder}. "
            "Expected names like mask_70.npy, ReLU_70.npy, SiLU_70.npy, ELU_70.npy"
        )

    # Decide which slices to include
    all_slices = sorted(found.keys())
    if slice_numbers is not None:
        slice_set = set(slice_numbers)
        slices = [s for s in all_slices if s in slice_set]
        if not slices:
            raise ValueError(
                f"None of the requested slice_numbers {slice_numbers} were found. "
                f"Available: {all_slices}"
            )
    else:
        slices = all_slices

    # Verify completeness per slice
    required = ("mask", "ReLU", "SiLU", "ELU")
    missing_report = []
    for s in slices:
        kinds = found.get(s, {})
        missing = [k for k in required if k not in kinds]
        if missing:
            missing_report.append((s, missing))
    if missing_report:
        msg = "Missing required files for some slices:\n"
        for s, miss in missing_report:
            msg += f"  slice {s}: missing {', '.join(miss)}\n"
        msg += "\nFix the folder contents or pass slice_numbers to select complete slices."
        raise FileNotFoundError(msg)

    # Load first to infer shapes for sanity
    def _load(path: str) -> np.ndarray:
        """Load a ``.npy`` file and validate that it is a 2-D or 3-D array."""
        arr = np.load(path)
        if arr.ndim not in (2, 3):
            raise ValueError(f"Unsupported array shape {arr.shape} in {path}. Expected 2D or 3D image.")
        return arr

    # Determine figure size
    nrows = len(slices)
    ncols = 4
    fig_w = figsize_per_cell[0] * ncols
    fig_h = figsize_per_cell[1] * nrows
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(fig_w, fig_h), dpi=dpi)

    # axes handling when nrows==1
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)

    # Column titles
    for c, t in enumerate(col_titles):
        axes[0, c].set_title(t, fontsize=12, pad=10)

    # Helper to display an array robustly
    def _imshow(ax, arr: np.ndarray):
        """Display ``arr`` on ``ax``, using colour mode for RGB/RGBA and greyscale otherwise."""
        # If RGB/RGBA, show directly
        if arr.ndim == 3 and arr.shape[2] in (3, 4):
            ax.imshow(arr, interpolation="nearest")
        else:
            ax.imshow(arr, cmap=cmap, interpolation="nearest", vmin=vmin, vmax=vmax)

    # Populate grid
    for r, s in enumerate(slices):
        row_files = found[s]
        imgs = [
            _load(row_files["mask"]),
            _load(row_files["ReLU"]),
            _load(row_files["SiLU"]),
            _load(row_files["ELU"]),
        ]

        for c in range(ncols):
            ax = axes[r, c]
            _imshow(ax, imgs[c])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(False)

        if show_row_labels:
            # Put slice number label on the leftmost panel
            axes[r, 0].set_ylabel(f"Slice {s}", fontsize=11, rotation=90, labelpad=14, va="center")

    plt.tight_layout()

    # Save (PNG/PDF/etc based on extension)
    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return out_path


if __name__ == '__main__':
    dataset_config = load_dataset_config("/config/dataset_config.yaml")
    model_config = load_model_config("/config/model_config.yaml")

    model = build_model(model_config=model_config.model, activation_config=model_config.activations)

    inference = SegmentationInference(
        model=model,
        model_path="/home/michal/PycharmProjects/PracaInzynierska/data/U-NET-SILU/weights/best.pt",
        device='cuda',
        transform_list=dataset_config.test_transforms,
        class_colors={
            1: (0, 255, 0),
            2: (255, 255, 0),
            3: (255, 0, 0),
        }
    )
    """
    for i in range(70, 102, 10):
        image, mask = load_figure("/home/michal/data/MRI/processed_copy/test/0", number=int(i))
        image, mask = inference.transform(image, mask)
        image = image.unsqueeze(0).to(inference.device)
        pred = inference.predict(image).numpy()

        gt_overlay = inference.overlay_mask(image.cpu().numpy(), mask.cpu().numpy())
        pred_overlay = inference.overlay_mask(image.cpu().numpy(), pred)
        print(gt_overlay.shape, pred_overlay.shape)
        print(type(gt_overlay), type(pred_overlay))

        np.save(f"/home/michal/Desktop/predictions/files/mask_{i}.npy", gt_overlay)
        np.save(f"/home/michal/Desktop/predictions/files/SILU_{i}.npy", pred_overlay)
    """
    print(os.listdir("/home/michal/Desktop/predictions/files"))

    saved = make_grid_figure_from_npy_folder(
        folder="/home/michal/Desktop/predictions/files",
        out_path="qualitative_grid.png",
        dpi=500,
        figsize_per_cell=(3.1, 3.1),
        show_row_labels=True,
    )
    print("Saved figure to:", saved)





