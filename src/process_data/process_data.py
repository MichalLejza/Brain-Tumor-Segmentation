import os
import SimpleITK as sitk
import numpy as np

from pathlib import Path
from tqdm import tqdm

from src.utils.image_utils import get_all_file_types, get_file_from_modality


def load_modalities(patient_path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Function gets path to a directory of a patient that contains NiFTI files (may contain segmentation mask),
    opens them and combines them into a single numpy array of dimensions and rearranges it into shape of (4, H, W, D).

    :param patient_path: Path to a directory of a patient
    :return: Tuple, where first element is numpy array of combined modalities (4, H, W, D) and second element is numpy array of masks (H, W, D)
    """

    # Checking if provided patient directory truly exists
    if not patient_path.exists():
        raise FileNotFoundError(f"[ERROR] Patient directory does not exist: {patient_path}")

    # Getting all possible modalities
    modalities: list[str] = get_all_file_types()

    # Removing segmentation modality, because we need to build numpy array of only images
    if "seg" in modalities:
        modalities.remove("seg")

    images_list: list[np.ndarray] = []

    # We go through each of modality, open it and add to images_list
    for modality in modalities:
        file_path: Path = get_file_from_modality(patient_path, modality)

        try:
            itk_img = sitk.ReadImage(str(file_path))
            img_array: np.ndarray = sitk.GetArrayFromImage(itk_img)
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to load image '{file_path}': {e}")

        images_list.append(img_array)

    # Stacking all modalities at axis 1, so that it looks like: (4, D, H, W)
    images = np.stack(images_list, axis=0).astype(np.float32)
    # Move axis from (4, D, H, W) to (4, H, W, D)
    images = np.moveaxis(images, 1, -1)

    # Checking if directory contains segmentation mask
    mask = None
    has_seg: bool = any("seg" in f.lower() for f in os.listdir(patient_path))

    # If directory contains segmentation mask
    if has_seg:
        mask_path: Path = get_file_from_modality(patient_dir=patient_path, modality="seg")
        # Open segmentation mask
        try:
            mask_itk = sitk.ReadImage(str(mask_path))
            mask_array: np.ndarray = sitk.GetArrayFromImage(mask_itk)
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to load mask image '{mask_path}'.\n{e}")

        # Mask axis from (D, H, W) to (H, W, D)
        mask = np.moveaxis(mask_array, 0, -1).astype(np.uint8)

    return images, mask


def save_slices(images: np.ndarray, mask: np.ndarray | None, output_dir: Path) -> None:
    """
    Function gets all modalities from patient, segmentation mask and directory were to save it.
    Main loop goes through each slice and saves slice from 4 modalities in form of binary file to output_dir,
    also main loop saves each slice of segmentation mask and saves it. Each mask is named mask_NUMBER.npy and
    corresponds to image saved as slice_NUMBER.npy

    :param images: Numpy array of dimensions (4, H, W, D) that contains all modalities from a single patient
    :param mask: Numpy array of a segmentation mask of dimensions (H, W, D) from a single patient. Variable is optional
    :param output_dir: Path to the output directory
    :return: None
    """

    os.makedirs(output_dir, exist_ok=True)

    # Checking if dimensions of file
    if images.ndim not in (3, 4):
        raise ValueError(f"[ERROR] 'images' must have shape (height, width, depth) or (modality, height, width, depth), got {images.shape}")

    # Getting dimensions of combined modalities
    _, height, width, depth = images.shape

    # If we provide a segmentation mask, we check if everything is all right
    if mask is not None:
        if mask.ndim != 3:
            raise ValueError(f"[ERROR] mask must have shape (height, width, depth), got {mask.shape}")
        if mask.shape != (height, width, depth):
            raise ValueError(f"[ERROR] Mask shape {mask.shape} does not match images shape (height, width, depth)={height, width, depth}")

    # We go through each slice (depth) and save them to separate files
    for i in range(depth):
        # Saving image
        image_slice = images[:, :, :, i].astype(np.float32)
        try:
            np.save(output_dir / f"slice_{i:03d}.npy", image_slice)
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to save image slice {i}: {e}")

        # Saving segmentation mask
        if mask is not None:
            mask_slice = mask[:, :, i].astype(np.uint8)
            try:
                np.save(output_dir / f"mask_{i:03d}.npy", mask_slice)
            except Exception as e:
                raise RuntimeError(f"[ERROR] Failed to save mask slice {i}.\n{e}")


def process_patient(patient_path: Path, output_dir: Path) -> None:
    """


    :param patient_path:
    :param output_dir:
    :return: None
    """

    if not patient_path.exists():
        raise FileNotFoundError(f"[ERROR] Patient directory does not exist: {patient_path}")

    #
    patient_name: str = patient_path.name
    target_dir: Path = output_dir / patient_name
    os.makedirs(target_dir, exist_ok=True)

    #
    try:
        images, mask = load_modalities(patient_path=patient_path)
    except Exception as e:
        raise RuntimeError(f"[ERROR] Failed to load modalities for patient '{patient_name}': {e}")

    #
    try:
        save_slices(
            images=images,
            mask=mask,
            output_dir=target_dir
        )
    except Exception as e:
        raise RuntimeError(f"[ERROR] Failed to save slices for patient '{patient_name}'.\n{e}")


def process_split(split_name: str, raw_path: Path, processed_path: Path) -> None:
    """


    :param split_name:
    :param raw_path:
    :param processed_path:
    :return: None
    """

    split_raw: Path = raw_path / split_name
    split_processed: Path = processed_path / split_name

    if not split_raw.exists():
        raise FileNotFoundError(f"[ERROR] Split directory does not exist: {split_raw}")

    os.makedirs(split_processed, exist_ok=True)
    patients: list[Path] = [p for p in split_raw.iterdir() if p.is_dir()]

    for patient_path in tqdm(patients, desc=f"Processing split '{split_name}'", leave=False):
        try:
            process_patient(
                patient_path=patient_path,
                output_dir=split_processed
            )
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to process patient '{patient_path.name}' in split '{split_name}'.\n{e}")


def prepare_dataset(raw_dir: str, processed_dir: str) -> None:
    """


    :param raw_dir:
    :param processed_dir:
    :return: None
    """

    raw_path: Path = Path(raw_dir)

    if not raw_path.exists():
        raise FileNotFoundError(f"[ERROR] Raw dataset directory does not exist: {raw_path}")

    processed_path: Path = Path(processed_dir)
    os.makedirs(processed_path, exist_ok=True)

    split_names: list[str] = [d.name for d in raw_path.iterdir() if d.is_dir()]

    for split in split_names:
        try:
            process_split(
                split_name=split,
                raw_path=raw_path,
                processed_path=processed_path
            )
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to process split '{split}'.\n{e}")


