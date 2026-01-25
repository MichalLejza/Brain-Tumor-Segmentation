import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def visualize_numpy_array_double(data: np.ndarray, mask: np.ndarray, modality_num: int = 0) -> None:
    modality = ['t1c', 't2w', 't2f', 't1n']

    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    axes[0].imshow(data[modality_num], cmap='gray')
    axes[0].set_title(modality[modality_num])
    axes[0].axis('off')
    axes[1].imshow(mask[0], cmap='gray')
    axes[1].set_title(f'Mask')
    axes[1].axis('off')

    plt.tight_layout()
    plt.show()

def visualize_numpy_slice(data: np.ndarray) -> None:
    modality = ['t1c', 't1n', 't2f', 't2w']

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for i in range(4):
        axes[i].imshow(data[i], cmap='gray')
        axes[i].set_title(modality[i])
        axes[i].axis('off')
    plt.show()



def visualize_sample_file(slice_path: Path) -> None:
    if not slice_path.exists():
        raise FileNotFoundError(f'Slice "{slice_path}" does not exists')

    data = np.load(slice_path)
    if data.shape[0] != 4:
        raise ValueError(f'Slice "{slice_path}" is not a 4D slice')

    modality = ['t1c', 't1n', 't2f', 't2w']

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

    modality = ['t1c', 't1n', 't2f', 't2w']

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


def visualize_sample(patient_path: Path, modality_num: int = 0, slice_number: int = 80) -> None:
    slice_path: Path = patient_path / f'slice_{slice_number:03d}.npy'
    mask_path: Path = patient_path / f'mask_{slice_number:03d}.npy'
    if not slice_path.exists() or (not mask_path.exists()):
        raise ValueError(f'Slice "{slice_path}" does not exists')
    data = np.load(slice_path)
    mask = np.load(mask_path)

    modality = ['t1c', 't1n', 't2f', 't2w']

    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    axes[0].imshow(data[modality_num], cmap='gray')
    axes[0].set_title(modality[modality_num])
    axes[0].axis('off')
    axes[1].imshow(mask[0], cmap='gray')
    axes[1].set_title(f'Mask')
    axes[1].axis('off')

    plt.tight_layout()
    plt.show()
