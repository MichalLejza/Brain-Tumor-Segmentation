from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def modality_names() -> list[str]:
    """Channel names of a slice, in the sorted order used by the preprocessing."""
    return ["t1c", "t1n", "t2f", "t2w"]


def load_slice_pair(patient_path: Path, slice_number: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Load slice_XXX.npy and mask_XXX.npy of one patient.

    :raises FileNotFoundError: If either file is missing.
    """
    slice_path: Path = patient_path / f"slice_{slice_number:03d}.npy"
    mask_path: Path = patient_path / f"mask_{slice_number:03d}.npy"
    if not slice_path.exists() or not mask_path.exists():
        raise FileNotFoundError(f'Slice "{slice_path}" or its mask does not exist')
    return np.load(slice_path), np.load(mask_path)


def show_panels(panels: list[tuple[str, np.ndarray]], columns: int, panel_size: float = 5.0) -> None:
    """Show grayscale images in a grid, one (title, image) pair per panel."""
    rows: int = -(-len(panels) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(panel_size * columns, panel_size * rows), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, (title, image) in zip(axes.flat, panels):
        axis.imshow(image, cmap="gray")
        axis.set_title(title)
    figure.tight_layout()
    plt.show()


def show_modalities(image: np.ndarray, mask: np.ndarray | None = None) -> None:
    """Show the four channels of a (4, H, W) slice side by side, plus the (1, H, W) mask if given."""
    panels: list[tuple[str, np.ndarray]] = list(zip(modality_names(), image))
    if mask is not None:
        panels.append(("Mask", mask[0]))
    show_panels(panels, columns=len(panels))


def show_slice_with_mask(image: np.ndarray, mask: np.ndarray, channel: int = 0) -> None:
    """Show one channel of a (4, H, W) slice next to its (1, H, W) mask."""
    show_panels([(modality_names()[channel], image[channel]), ("Mask", mask[0])], columns=2, panel_size=10.0)


def show_transform_comparison(image: np.ndarray, transformed_image: np.ndarray, mask: np.ndarray,
                              transformed_mask: np.ndarray) -> None:
    """Show the first channel (T1c) and the mask before and after an augmentation."""
    show_panels([
        ("T1c", image[0]), ("Mask", mask[0]),
        ("Augmented T1c", transformed_image[0]), ("Mask transformed", transformed_mask[0]),
    ], columns=2)


def show_slice_file(slice_path: Path) -> None:
    """
    Show all channels of a slice_XXX.npy file.

    :raises FileNotFoundError: If the file does not exist.
    :raises ValueError: If the slice does not have 4 channels.
    """
    if not slice_path.exists():
        raise FileNotFoundError(f'Slice "{slice_path}" does not exist')
    image: np.ndarray = np.load(slice_path)
    if image.shape[0] != 4:
        raise ValueError(f'Slice "{slice_path}" does not have 4 channels')
    show_modalities(image)


def save_slice_mask_images(patient_dir: Path, saving_dir: Path) -> None:
    """Save FLAIR (channel 2) and mask side by side as <saving_dir>/<n>.png for every slice of a patient."""
    saving_dir.mkdir(parents=True, exist_ok=True)
    slice_paths: list[Path] = sorted(patient_dir.glob("slice_*.npy"))
    for figure_number, slice_path in enumerate(slice_paths):
        image: np.ndarray = np.load(slice_path)
        mask: np.ndarray = np.load(patient_dir / slice_path.name.replace("slice_", "mask_"))
        figure, axes = plt.subplots(1, 2, figsize=(24, 20))
        for axis, picture in zip(axes, (image[2], mask[0])):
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
