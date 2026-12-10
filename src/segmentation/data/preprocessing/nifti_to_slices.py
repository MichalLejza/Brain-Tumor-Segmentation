import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from tqdm import tqdm

from segmentation.data.preprocessing.io import get_all_file_types, get_file_from_modality


def read_volume(volume_path: Path) -> np.ndarray:
    """
    Read a NIfTI volume as a (D, H, W) array.

    :raises RuntimeError: If SimpleITK cannot read the file.
    """
    try:
        return sitk.GetArrayFromImage(sitk.ReadImage(str(volume_path)))
    except Exception as error:
        raise RuntimeError(f"Failed to load image '{volume_path}': {error}") from error


def load_modalities(patient_path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Load every input modality and, if present, the segmentation of one patient.

    Modalities are stacked in sorted tag order (t1c, t1n, t2f, t2w for BraTS); the trained
    models expect exactly this channel order.

    :param patient_path: Folder with the patient's NIfTI files.
    :return: (images of shape (C, H, W, D) float32, mask of shape (H, W, D) uint8 or None).
    :raises FileNotFoundError: If the folder does not exist.
    :raises RuntimeError: If a volume cannot be read.
    """
    if not patient_path.exists():
        raise FileNotFoundError(f"[ERROR] Patient directory does not exist: {patient_path}")

    modalities: list[str] = [modality for modality in get_all_file_types(str(patient_path)) if modality != "seg"]
    volumes: list[np.ndarray] = [read_volume(get_file_from_modality(patient_path, modality))
                                 for modality in modalities]
    # SimpleITK gives (D, H, W); slicing code expects depth last.
    images: np.ndarray = np.moveaxis(np.stack(volumes, axis=0).astype(np.float32), 1, -1)

    mask: np.ndarray | None = None
    if any("seg" in file_name.lower() for file_name in os.listdir(patient_path)):
        segmentation: np.ndarray = read_volume(get_file_from_modality(patient_dir=patient_path, modality="seg"))
        mask = np.moveaxis(segmentation, 0, -1).astype(np.uint8)
    return images, mask


def save_slices(images: np.ndarray, mask: np.ndarray | None, output_dir: Path) -> None:
    """
    Write one slice_XXX.npy of shape (C, H, W) float32 per depth index and, with a mask,
    one mask_XXX.npy of shape (1, H, W) uint8.

    :param images: Volume of shape (C, H, W, D).
    :param mask: Segmentation of shape (H, W, D), or None.
    :param output_dir: Destination folder (created if missing).
    :raises ValueError: If the shapes are wrong or do not match.
    """
    os.makedirs(output_dir, exist_ok=True)
    if images.ndim != 4:
        raise ValueError(f"[ERROR] 'images' must have shape (modality, height, width, depth), got {images.shape}")
    _channel_count, height, width, depth = images.shape
    if mask is not None and mask.shape != (height, width, depth):
        raise ValueError(f"[ERROR] Mask shape {mask.shape} does not match images shape "
                         f"(height, width, depth)={height, width, depth}")

    for depth_index in range(depth):
        np.save(output_dir / f"slice_{depth_index:03d}.npy", images[:, :, :, depth_index].astype(np.float32))
        if mask is not None:
            mask_slice: np.ndarray = mask[np.newaxis, :, :, depth_index].astype(np.uint8)
            np.save(output_dir / f"mask_{depth_index:03d}.npy", mask_slice)


def process_patient(patient_path: Path, output_dir: Path) -> None:
    """
    Convert one patient's NIfTI volumes into per-slice files in output_dir/<patient name>.

    :raises FileNotFoundError: If the patient folder does not exist.
    :raises RuntimeError: If loading or saving fails.
    """
    if not patient_path.exists():
        raise FileNotFoundError(f"[ERROR] Patient directory does not exist: {patient_path}")
    try:
        images, mask = load_modalities(patient_path=patient_path)
        save_slices(images=images, mask=mask, output_dir=output_dir / patient_path.name)
    except (OSError, ValueError, RuntimeError) as error:
        raise RuntimeError(f"Failed to process patient '{patient_path.name}': {error}") from error


def prepare_dataset(raw_dir: str, processed_dir: str) -> None:
    """
    Convert raw_dir/<split>/<patient>/*.nii.gz into processed_dir/<split>/<patient>/slice_XXX.npy
    (and mask_XXX.npy) for every split folder found in `raw_dir`.

    :raises RuntimeError: If any patient fails, naming the split and the patient.
    """
    raw_path: Path = Path(raw_dir)
    processed_path: Path = Path(processed_dir)
    os.makedirs(processed_path, exist_ok=True)

    for split_path in [path for path in raw_path.iterdir() if path.is_dir()]:
        split_output: Path = processed_path / split_path.name
        os.makedirs(split_output, exist_ok=True)
        patient_paths: list[Path] = [path for path in split_path.iterdir() if path.is_dir()]
        for patient_path in tqdm(patient_paths, desc=f"Processing split '{split_path.name}'", leave=False):
            try:
                process_patient(patient_path=patient_path, output_dir=split_output)
            except RuntimeError as error:
                raise RuntimeError(f"Failed to process split '{split_path.name}': {error}") from error
