import os
from pathlib import Path
from typing import List, Any

import SimpleITK as sitk
import numpy as np
from numpy import ndarray, dtype
from tqdm import tqdm

from .image_utils import get_all_file_types, get_file_from_modality


def load_modalities(patient_path: Path) -> tuple[ndarray[Any, dtype[Any]], ndarray[Any, dtype[Any]]] | tuple[
    ndarray[Any, dtype[Any]], None]:
    modalities: List[str] = get_all_file_types()
    if 'seg' in modalities:
        modalities.remove('seg')

    images_list = []
    shape_ref = None
    for modality in modalities:
        file_path: Path = get_file_from_modality(patient_path, modality)
        if not file_path.exists():
            raise FileNotFoundError(f"Nie znaleziono pliku modalności '{modality}' w {patient_path}")
        img_itk = sitk.ReadImage(str(file_path))
        img_array = sitk.GetArrayFromImage(img_itk)

        if shape_ref is None:
            shape_ref = img_array.shape
        elif shape_ref != img_array.shape:
            raise ValueError(f"Niezgodny kształt modalności '{modality}': {img_array.shape} != {shape_ref}")
        images_list.append(img_array)

    images = np.stack(images_list, axis=0)
    images = np.moveaxis(images, 1, -1)
    images = images.astype(np.float32)

    if len(os.listdir(patient_path)) == 5:
        mask_path = get_file_from_modality(patient_path, 'seg')
        if not mask_path.exists():
            raise FileNotFoundError(f"Nie znaleziono maski w {patient_path}")
        mask_itk = sitk.ReadImage(str(mask_path))
        mask_array = sitk.GetArrayFromImage(mask_itk)

        if shape_ref != mask_array.shape:
            raise ValueError(f"Niezgodny kształt maski '{mask_path}': {mask_array.shape} != {shape_ref}")
        mask = np.moveaxis(mask_array, 0, -1).astype(np.uint8)  # (H, W, D)
        return images, mask

    return images, None


def save_slices(images: np.ndarray, mask: np.ndarray, output_dir: Path):
    os.makedirs(output_dir, exist_ok=True)
    depth = images.shape[-1]

    for i in range(depth):
        image_slice = images[:, :, :, i]
        np.save(output_dir / f"slice_{i:03d}.npy", image_slice.astype(np.float32))
        if mask is not None:
            mask_slice = mask[:, :, i][None, ...]
            np.save(output_dir / f"mask_{i:03d}.npy", mask_slice.astype(np.uint8))


def process_patient(patient_path: Path, output_dir: Path):
    patient_name = patient_path.name
    output_dir = output_dir / patient_name

    images, mask = load_modalities(patient_path)
    save_slices(images, mask, output_dir)


def process_split(split_name: str, raw_dir: Path, processed_dir: Path):
    split_raw = raw_dir / split_name
    split_processed = processed_dir / split_name
    os.makedirs(split_processed, exist_ok=True)

    patients = [p for p in split_raw.iterdir() if p.is_dir()]
    for patient_path in tqdm(patients, desc=f"Processing {split_name}"):
        process_patient(patient_path, split_processed)


def prepare_dataset(raw_dir: str, processed_dir: str):
    raw_root = Path(raw_dir)
    processed_root = Path(processed_dir)
    os.makedirs(processed_root, exist_ok=True)
    for split in os.listdir(raw_root):
        process_split(split, raw_root, processed_root)
