import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from segmentation.brats.mri_modalities import flair_channel
from segmentation.data.loading.slice_mask_pairs import get_mask_path, list_slice_files, load_patient_slices
from segmentation.inference.mask_overlay import overlay_mask
from segmentation.inference.predictor import Predictor


def save_slice_mask_images(patient_dir: Path, saving_dir: Path) -> None:
    """Save FLAIR and mask side by side as <saving_dir>/<n>.png for every slice of a patient."""
    saving_dir.mkdir(parents=True, exist_ok=True)
    for figure_number, slice_path in enumerate(list_slice_files(patient_dir)):
        image: np.ndarray = np.load(slice_path)
        mask: np.ndarray = np.load(get_mask_path(slice_path))
        figure, axes = plt.subplots(1, 2, figsize=(24, 20))
        for axis, picture in zip(axes, (image[flair_channel()], mask[0])):
            axis.imshow(picture, cmap="gray")
            axis.axis("off")
        figure.tight_layout()
        figure.savefig(saving_dir / f"{figure_number}.png", bbox_inches="tight", pad_inches=0.1)
        plt.close(figure)


def save_slice_overview_grids(sample_dir: Path, saving_dir: Path, file_prefix: str = "slice_",
                              channel: int = 2) -> None:
    """
    For every patient folder with at least 100 files of the given kind, save a 7x7 grid of
    every second slice around the middle of the volume.

    :param sample_dir: Folder with one subfolder per patient.
    :param saving_dir: Destination; figures are named <patient>_<channel>.png.
    :param file_prefix: "slice_" for images or "mask_" for masks.
    :param channel: Channel to show (masks have only channel 0).
    """
    saving_dir.mkdir(parents=True, exist_ok=True)
    for patient_dir in sorted(path for path in sample_dir.iterdir() if path.is_dir()):
        file_paths: list[Path] = sorted(patient_dir.glob(f"{file_prefix}*.npy"))
        if len(file_paths) < 100:
            continue
        first_index: int = (len(file_paths) - 98) // 2
        chosen_paths: list[Path] = file_paths[first_index:first_index + 98:2]

        figure, axes = plt.subplots(7, 7, figsize=(20, 24))
        for axis, file_path in zip(axes.flat, chosen_paths):
            axis.imshow(np.load(file_path)[channel], cmap="gray")
            axis.axis("off")
        figure.tight_layout()
        figure.savefig(saving_dir / f"{patient_dir.name}_{channel}.png", bbox_inches="tight", pad_inches=0.2)
        plt.close(figure)


def visualize_series(predictor: Predictor, patient_path: str, save_dir: str) -> None:
    """
    Save a three-panel figure (FLAIR slice, ground truth overlay, prediction overlay)
    for every slice of a patient, as <save_dir>/<patient folder name>/slice_XXX.png.

    :param predictor: Predictor holding the trained model.
    :param patient_path: Directory with slice_XXX.npy / mask_XXX.npy files.
    :param save_dir: Root directory for the figures.
    """
    output_dir: Path = Path(save_dir) / Path(patient_path).name
    os.makedirs(output_dir, exist_ok=True)

    for slice_number, (image, mask) in enumerate(load_patient_slices(Path(patient_path))):
        image_tensor, mask_tensor = predictor.transforms(image, mask)
        batch: torch.Tensor = image_tensor.unsqueeze(0)
        batch_array: np.ndarray = batch.numpy()
        panels: list[tuple[str, np.ndarray, str | None]] = [
            ("Slice", image_tensor[flair_channel()].numpy(), "gray"),
            ("Ground Truth", overlay_mask(batch_array, mask_tensor.numpy()), None),
            ("Prediction", overlay_mask(batch_array, predictor.predict(batch).numpy()), None),
        ]

        figure, axes = plt.subplots(1, 3, figsize=(15, 5))
        for axis, (title, picture, color_map) in zip(axes, panels):
            axis.imshow(picture, cmap=color_map)
            axis.set_title(title)
            axis.axis("off")
        figure.tight_layout()
        figure.savefig(output_dir / f"slice_{slice_number:03d}.png", dpi=200)
        plt.close(figure)
