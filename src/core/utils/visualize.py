import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import os


def visualize_transform(slice: np.ndarray, slice_transformed, mask, mask_transformed) -> None:
    """
    Display original and augmented slice/mask pairs in a 2×2 grid.

    :param slice: Original image array of shape ``(C, H, W)``.
    :param slice_transformed: Augmented image array of the same shape.
    :param mask: Original mask array.
    :param mask_transformed: Augmented mask array.
    """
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
    """
    Display all four MRI modalities of a single slice side-by-side.

    :param data: Numpy array of shape ``(4, H, W)`` with channels ordered t1c, t1n, t2f, t2w.
    """
    modality = ['t1c', 't1n', 't2f', 't2w']

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for i in range(4):
        axes[i].imshow(data[i], cmap='gray')
        axes[i].set_title(modality[i])
        axes[i].axis('off')
    plt.show()


def visualise_slice_mask(patient_dir: str, saving_dir: str) -> None:
    """
    Save side-by-side slice/mask PNG images for every slice in a patient directory.

    :param patient_dir: Path to a patient folder containing ``slice_*.npy`` and ``mask_*.npy`` files.
    :param saving_dir: Directory where output PNG images will be written (created if absent).
    """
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
    """
    Save a 7×7 grid of evenly spaced mask slices for each patient folder in ``sample_dir``.

    Only patients with at least 100 mask slices are processed.

    :param sample_dir: Root directory whose sub-folders each represent a patient.
    :param saving_dir: Directory where output PNG grids will be written (created if absent).
    """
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
    """
    Save a 7×7 grid of evenly spaced slice images for each patient folder in ``sample_dir``.

    Only patients with at least 100 slice files are processed.

    :param sample_dir: Root directory whose sub-folders each represent a patient.
    :param saving_dir: Directory where output PNG grids will be written (created if absent).
    :param modality: Channel index to display (0=t1c, 1=t1n, 2=t2f, 3=t2w).
    """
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
    """
    Display one MRI modality and its corresponding mask side-by-side.

    :param data: Image array of shape ``(C, H, W)``.
    :param mask: Mask array of shape ``(1, H, W)`` or ``(H, W)``.
    :param modality_num: Channel index to display (0=t1c, 1=t2w, 2=t2f, 3=t1n).
    """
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
    """
    Display all four MRI modalities of a single slice side-by-side.

    :param data: Numpy array of shape ``(4, H, W)`` with channels ordered t1c, t1n, t2f, t2w.
    """
    modality = ['t1c', 't1n', 't2f', 't2w']

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for i in range(4):
        axes[i].imshow(data[i], cmap='gray')
        axes[i].set_title(modality[i])
        axes[i].axis('off')
    plt.show()



def visualize_sample_file(slice_path: Path) -> None:
    """
    Load a ``.npy`` slice file and display all four MRI modalities.

    :param slice_path: Path to a ``slice_*.npy`` file with shape ``(4, H, W)``.
    :raises FileNotFoundError: If the file does not exist.
    :raises ValueError: If the array's first dimension is not 4.
    """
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
    """
    Display all four MRI modalities alongside the segmentation mask for one slice.

    :param patient_path: Path to the patient directory containing ``slice_*.npy`` and ``mask_*.npy`` files.
    :param slice_number: Zero-based slice index to display.
    :raises ValueError: If either the slice or mask file does not exist.
    """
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
    """
    Display one MRI modality and its segmentation mask side-by-side for a single slice.

    :param patient_path: Path to the patient directory.
    :param modality_num: Channel index to display (0=t1c, 1=t1n, 2=t2f, 3=t2w).
    :param slice_number: Zero-based slice index to display.
    :raises ValueError: If either the slice or mask file does not exist.
    """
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
