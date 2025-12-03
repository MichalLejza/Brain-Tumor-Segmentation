from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.dataset_handler.transforms import Transforms


def visualize_sample_file(slice_path: Path) -> None:
    if not slice_path.exists():
        raise FileNotFoundError(f'Slice "{slice_path}" does not exists')

    data = np.load(slice_path)
    if data.shape[0] != 4:
        raise ValueError(f'Slice "{slice_path}" is not a 4D slice')

    modality = ['t1c', 't2w', 't2f', 't1n']

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for i in range(4):
        axes[i].imshow(data[i], cmap='gray')
        axes[i].set_title(modality[i])
        axes[i].axis('off')
    plt.show()


def visualize_sample_with_mask(patient_path: Path, slice_number: int = 80) -> None:
    slice_path: Path = patient_path / f'slice_{slice_number:03d}.npy'
    mask_path: Path = patient_path / f'mask_{slice_number:03d}.npy'
    if not slice_path.exists() or (not mask_path.exists()):
        raise ValueError(f'Slice "{slice_path}" does not exists')
    data = np.load(slice_path)
    mask = np.load(mask_path)

    modality = ['t1c', 't2w', 't2f', 't1n']

    fig, axes = plt.subplots(4, 2, figsize=(10, 20))
    for i in range(4):
        axes[i, 0].imshow(data[i], cmap='gray')
        axes[i, 0].set_title(modality[i])
        axes[i, 0].axis('off')
        axes[i, 1].imshow(mask[0], cmap='gray')
        axes[i, 1].set_title(f'Mask')
        axes[i, 1].axis('off')

    plt.tight_layout()
    plt.show()


def visualize_sample_with_mask_with_transform(patient_path: Path, slice_number: int = 80) -> None:
    slice_path: Path = patient_path / f'slice_{slice_number:03d}.npy'
    mask_path: Path = patient_path / f'mask_{slice_number:03d}.npy'
    if not slice_path.exists() or (not mask_path.exists()):
        raise ValueError(f'Slice "{slice_path}" does not exists')
    data = np.load(slice_path)
    mask = np.load(mask_path)
    transform = Transforms()

    modality = ['t1c', 't2w', 't2f', 't1n']

    image, mask_changed = transform(data, mask)

    fig, axes = plt.subplots(4, 4, figsize=(20, 20))
    for i in range(4):
        axes[i, 0].imshow(data[i], cmap='gray')
        axes[i, 0].set_title(modality[i])
        axes[i, 0].axis('off')
        axes[i, 1].imshow(mask[0], cmap='gray')
        axes[i, 1].set_title(f'Mask')
        axes[i, 1].axis('off')
        axes[i, 2].imshow(image[i].numpy(), cmap='gray')
        axes[i, 2].set_title(f'{modality[i]} after transform')
        axes[i, 2].axis('off')
        axes[i, 3].imshow(mask_changed[0].numpy(), cmap='gray')
        axes[i, 3].set_title(f'Mask')
        axes[i, 3].axis('off')

    plt.tight_layout()
    plt.show()

