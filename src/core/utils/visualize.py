import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import os


def visualize_transform(slice: np.ndarray, slice_transformed, mask, mask_transformed) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes[0, 0].imshow(slice[0], cmap='gray')
    axes[0, 0].set_title("T1c")
    axes[0, 0].axis('off')
    axes[1, 0].imshow(slice_transformed[0], cmap='gray')
    axes[1, 0].set_title("Augmented T1c")
    axes[1, 0].axis('off')
    axes[0, 1].imshow(mask[0], cmap='gray')
    axes[0, 1].set_title("Mask")
    axes[0, 1].axis('off')
    axes[1, 1].imshow(mask_transformed[0], cmap='gray')
    axes[1, 1].set_title("Mask transformed")
    axes[1, 1].axis('off')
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


def visualise_slice_mask(patient_dir: str, saving_dir: str) -> None:
    os.makedirs(saving_dir, exist_ok=True)

    slices = sorted(f for f in os.listdir(patient_dir) if f.endswith('.npy') and f.startswith('slice_'))
    masks =  sorted(f for f in os.listdir(patient_dir) if f.endswith('.npy') and f.startswith('mask_'))

    for i in range(len(slices)):
        slice_path = os.path.join(patient_dir, slices[i])
        mask_file = os.path.join(patient_dir, masks[i])
        fig, axes = plt.subplots(1, 2, figsize=(24, 20))
        slice_content = np.load(slice_path)
        masks_content = np.load(mask_file)

        axes[0].imshow(slice_content[2], cmap='gray')
        axes[0].axis('off')
        axes[1].imshow(masks_content[0], cmap='gray')
        axes[1].axis('off')

        save_path = os.path.join(saving_dir, f"{i}.png")
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
        plt.close()



def visualise_100_masks(sample_dir: str, saving_dir: str) -> None:
    os.makedirs(saving_dir, exist_ok=True)

    for folder_name in os.listdir(sample_dir):
        folder_path = os.path.join(sample_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue

        npy_files = sorted(f for f in os.listdir(folder_path) if f.endswith('.npy') and f.startswith('mask_'))

        if len(npy_files) < 100:
            continue

        fig, axes = plt.subplots(7, 7, figsize=(20, 24))

        beginning_index = (len(npy_files) - 98) // 2

        for i in range(49):
            file_path = os.path.join(folder_path, npy_files[beginning_index])
            arr = np.load(file_path)
            beginning_index += 2

            slice_img = arr[0]
            ax = axes[i // 7][i % 7]
            ax.imshow(slice_img, cmap='gray')
            ax.axis('off')

        plt.tight_layout()
        save_path = os.path.join(saving_dir, f"{folder_name}.png")
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0.2)
        plt.close()


def visualize_100_photos(sample_dir: str, saving_dir: str, modality: int) -> None:
    os.makedirs(saving_dir, exist_ok=True)

    for folder_name in os.listdir(sample_dir):
        folder_path = os.path.join(sample_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue

        npy_files = sorted(f for f in os.listdir(folder_path) if f.endswith('.npy') and f.startswith('slice_'))

        if len(npy_files) < 100:
            continue

        fig, axes = plt.subplots(7, 7, figsize=(20, 24))

        beginning_index = (len(npy_files) - 98) // 2

        for i in range(49):
            file_path = os.path.join(folder_path, npy_files[beginning_index])
            arr = np.load(file_path)
            beginning_index += 2

            slice_img = arr[modality]
            ax = axes[i // 7][i % 7]
            ax.imshow(slice_img, cmap='gray')
            ax.axis('off')

        plt.tight_layout()
        save_path = os.path.join(saving_dir, f"{folder_name}_{modality}.png")
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0.2)
        plt.close()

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
