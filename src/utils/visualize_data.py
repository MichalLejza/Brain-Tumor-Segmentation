from pathlib import Path
import numpy as np
from collections import Counter
from .image_utils import load_dataset_config
import matplotlib.pyplot as plt
import os
from src.dataset_handler.transforms import Transforms


def generate_files_report() -> None:
    dataset_config = load_dataset_config()
    processed_dir: Path = Path(dataset_config['data']['processed']['processed_dir'])
    print(f"===== Number of processed images per split report =====")

    for split in os.listdir(processed_dir):
        split_path: Path = processed_dir / split
        print(f'=== Report for {split} ===')
        print(f' Number of patients: {len(os.listdir(split_path))}')

        count_masks: int = 0
        count_photos: int = 0

        for patients in os.listdir(split_path):
            patient_path: Path = split_path / patients
            image_files = sorted(patient_path.glob("slice_*.npy"))
            mask_files = sorted(patient_path.glob("mask_*.npy"))
            count_masks += len(image_files)
            count_photos += len(mask_files)
        print(f' Number of images: {count_masks}')
        print(f' Number of masks: {count_photos}')
        print()


def generate_slices_report() -> None:
    dataset_config = load_dataset_config()
    processed_dir: Path = Path(dataset_config['data']['processed']['processed_dir'])
    print(f"===== Number of different slices number per split report =====")
    for split in os.listdir(processed_dir):
        split_path: Path = processed_dir / split
        print(f'=== Report for {split} ===')

        combination_counter = Counter()
        for patients in split_path.iterdir():
            if not patients.is_dir():
                continue

            image_count = len(list(patients.glob("slice_*.npy")))
            mask_count = len(list(patients.glob("mask_*.npy")))

            combination_counter[(image_count, mask_count)] += 1

        for (image_count, mask_count), count in combination_counter.items():
            print(f' {count} patients with {image_count} images and {mask_count} masks')
        print()


def generate_shape_report() -> None:
    dataset_config = load_dataset_config()
    processed_dir: Path = Path(dataset_config['data']['processed']['processed_dir'])
    print(f"===== Number of different shapes number per split report =====")
    for split in os.listdir(processed_dir):
        split_path: Path = processed_dir / split
        print(f'=== Report for {split} ===')

        image_shapes_counter = Counter()
        mask_shapes_counter = Counter()
        total_patients: int = 0

        for patient_path in split_path.iterdir():
            if not patient_path.is_dir():
                continue
            total_patients += 1

            image_files = sorted(patient_path.glob("slice_*.npy"))
            mask_files = sorted(patient_path.glob("mask_*.npy"))

            for img_file in image_files:
                img = np.load(img_file)
                image_shapes_counter[img.shape] += 1

            for mask_file in mask_files:
                mask = np.load(mask_file)
                mask_shapes_counter[mask.shape] += 1

        print(f"\n=== Raport dla splitu: {split} ===")
        print(f"Liczba pacjentów: {total_patients}")
        print("\nObrazy:")
        for shape, count in image_shapes_counter.items():
            print(f"  Kształt {shape}: {count} plików")

        if mask_shapes_counter:
            print("\nMaski:")
            for shape, count in mask_shapes_counter.items():
                print(f"  Kształt {shape}: {count} plików")
        else:
            print("\nMaski: brak w tym splitcie")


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

