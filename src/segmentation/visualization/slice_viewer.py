from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from segmentation.brats.mri_modalities import modality_names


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
