from __future__ import annotations

import os
import re
from typing import Dict, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt


def _load_npy(path: str) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Unsupported array shape {arr.shape} in {path}. Expected 2D or 3D image.")
    return arr


def _find_files_for_slice(folder: str, slice_num: int) -> Dict[str, str]:
    """
    Finds: mask_<N>.npy, ReLU_<N>.npy, SiLU_<N>.npy, ELU_<N>.npy in folder (case-insensitive).
    Returns dict with keys: mask, ReLU, SiLU, ELU
    """
    folder = os.path.abspath(folder)
    if not os.path.isdir(folder):
        raise NotADirectoryError(f"Not a folder: {folder}")

    want = {"mask": None, "ReLU": None, "SiLU": None, "ELU": None}

    pat = re.compile(r"^(mask|relu|silu|elu)_(\d+)\.npy$", re.IGNORECASE)
    for fn in os.listdir(folder):
        m = pat.match(fn)
        if not m:
            continue
        kind_raw, n_raw = m.group(1), m.group(2)
        if int(n_raw) != int(slice_num):
            continue

        kind_l = kind_raw.lower()
        if kind_l == "mask":
            want["mask"] = os.path.join(folder, fn)
        elif kind_l == "relu":
            want["ReLU"] = os.path.join(folder, fn)
        elif kind_l == "silu":
            want["SiLU"] = os.path.join(folder, fn)
        elif kind_l == "elu":
            want["ELU"] = os.path.join(folder, fn)

    missing = [k for k, v in want.items() if v is None]
    if missing:
        raise FileNotFoundError(
            f"Missing files for slice {slice_num}: {', '.join(missing)}. "
            f"Expected mask_{slice_num}.npy, ReLU_{slice_num}.npy, SiLU_{slice_num}.npy, ELU_{slice_num}.npy"
        )
    return want  # type: ignore


def _compute_roi_from_overlay_rgb(
    img: np.ndarray,
    margin_ratio: float = 0.15,
    min_size: int = 96,
    colorfulness_thresh: float = 0.18
) -> Tuple[int, int, int, int]:
    """
    Compute ROI bbox (y0, y1, x0, x1) from a *color overlay image* (RGB/RGBA).
    Heuristic: overlay pixels tend to be "colorful" (channels differ), unlike grayscale MRI background.

    If no colorful pixels are found, falls back to a centered ROI.
    """
    if img.ndim != 3 or img.shape[2] not in (3, 4):
        raise ValueError("ROI auto-detection expects an RGB/RGBA image. Pass roi manually for 2D images.")

    rgb = img[..., :3].astype(np.float32)

    # Normalize to [0,1] if data seems in 0..255
    if rgb.max() > 1.5:
        rgb = rgb / 255.0

    # "Colorfulness" measure: max-min across channels per pixel
    col = (rgb.max(axis=2) - rgb.min(axis=2))

    # Exclude pure black background
    intensity = rgb.mean(axis=2)
    mask = (col > colorfulness_thresh) & (intensity > 0.05)

    ys, xs = np.where(mask)
    H, W = rgb.shape[:2]

    if ys.size == 0:
        # fallback: centered ROI
        cy, cx = H // 2, W // 2
        half = max(min_size // 2, 48)
        y0, y1 = max(cy - half, 0), min(cy + half, H)
        x0, x1 = max(cx - half, 0), min(cx + half, W)
        return y0, y1, x0, x1

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    box_h, box_w = (y1 - y0), (x1 - x0)
    pad_y = int(np.ceil(box_h * margin_ratio))
    pad_x = int(np.ceil(box_w * margin_ratio))

    y0 = max(y0 - pad_y, 0)
    y1 = min(y1 + pad_y, H)
    x0 = max(x0 - pad_x, 0)
    x1 = min(x1 + pad_x, W)

    # enforce minimum size
    roi_h, roi_w = (y1 - y0), (x1 - x0)
    if roi_h < min_size:
        extra = min_size - roi_h
        y0 = max(y0 - extra // 2, 0)
        y1 = min(y1 + (extra - extra // 2), H)
    if roi_w < min_size:
        extra = min_size - roi_w
        x0 = max(x0 - extra // 2, 0)
        x1 = min(x1 + (extra - extra // 2), W)

    return int(y0), int(y1), int(x0), int(x1)


def make_zoom_row_figure_from_overlays(
    folder: str,
    slice_num: int,
    out_path: str = "zoom_row.png",
    roi: Optional[Tuple[int, int, int, int]] = None,
    margin_ratio: float = 0.15,
    min_roi_size: int = 96,
    colorfulness_thresh: float = 0.18,
    dpi: int = 400,
    figsize: Tuple[float, float] = (14.0, 3.6),
    col_titles: Tuple[str, str, str, str] = ("Ground Truth", "ReLU", "SiLU", "ELU"),
    cmap_for_2d: str = "gray",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> str:
    """
    Creates a 1x4 figure of *zoomed-in* overlays for a selected slice number:
    [GT, ReLU, SiLU, ELU]

    If roi is None:
      - tries to auto-detect ROI from GT image assuming it's RGB/RGBA overlay
      - if GT is 2D, you MUST pass roi manually

    Saves to out_path and returns the absolute saved path.
    """
    files = _find_files_for_slice(folder, slice_num)

    gt = _load_npy(files["mask"])
    relu = _load_npy(files["ReLU"])
    silu = _load_npy(files["SiLU"])
    elu = _load_npy(files["ELU"])

    # Basic shape sanity (allow slight differences only if you really want; here we enforce)
    shapes = [gt.shape[:2], relu.shape[:2], silu.shape[:2], elu.shape[:2]]
    if len(set(shapes)) != 1:
        raise ValueError(f"Images for slice {slice_num} have inconsistent spatial sizes: {shapes}")

    # ROI
    if roi is None:
        if gt.ndim == 3 and gt.shape[2] in (3, 4):
            roi = _compute_roi_from_overlay_rgb(
                gt, margin_ratio=margin_ratio, min_size=min_roi_size, colorfulness_thresh=colorfulness_thresh
            )
        else:
            raise ValueError(
                "GT appears to be 2D (grayscale). Auto ROI detection needs RGB/RGBA overlays.\n"
                "Pass roi=(y0,y1,x0,x1) manually."
            )

    y0, y1, x0, x1 = roi

    imgs = [gt, relu, silu, elu]
    crops = [im[y0:y1, x0:x1, ...] if im.ndim == 3 else im[y0:y1, x0:x1] for im in imgs]

    fig, axes = plt.subplots(1, 4, figsize=figsize, dpi=dpi)
    for c, (ax, crop) in enumerate(zip(axes, crops)):
        ax.set_title(col_titles[c], fontsize=12, pad=8)
        if crop.ndim == 3 and crop.shape[2] in (3, 4):
            ax.imshow(crop, interpolation="nearest")
        else:
            ax.imshow(crop, cmap=cmap_for_2d, interpolation="nearest", vmin=vmin, vmax=vmax)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_frame_on(False)

    plt.tight_layout()
    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return out_path


# -----------------------
# Example usage
# -----------------------
if __name__ == "__main__":
    folder = "/home/michal/Desktop/predictions/files"
    slice_num = 70

    saved = make_zoom_row_figure_from_overlays(
        folder=folder,
        slice_num=slice_num,
        out_path=f"zoom_slice_{slice_num}.png",
        margin_ratio=0.03,
        min_roi_size=90,
        colorfulness_thresh=0.16,
        dpi=450
    )
    print("Saved:", saved)

    # If you ever need to pass ROI manually (y0, y1, x0, x1):
    # saved = make_zoom_row_figure_from_overlays(folder, 80, "zoom_80.png", roi=(60, 180, 120, 240))
