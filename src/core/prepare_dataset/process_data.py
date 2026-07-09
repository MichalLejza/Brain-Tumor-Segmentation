import os
import SimpleITK as sitk
import numpy as np

from pathlib import Path
from tqdm import tqdm

from src.core.prepare_dataset.utils import get_all_file_types, get_file_from_modality


def load_modalities(patient_path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Load all imaging modalities (and optionally the segmentation) from a single patient directory.

    The function expects `patient_path` to contain NIfTI files where the modality identifier can be
    extracted from the filename (see get_file_modality in utils). It loads all available modalities
    except "seg", stacks them into a single array, and returns:

      - images: array with shape (C, H, W, D) where C is the number of modalities (typically 4)
      - mask: optional segmentation array with shape (H, W, D) if a "seg" file exists, otherwise None

    Implementation details:
      - SimpleITK returns arrays in (D, H, W) order. After stacking modalities to (C, D, H, W),
        axes are rearranged to (C, H, W, D) for downstream slicing.

    :param patient_path: Path to a patient directory containing NIfTI files (modalities and optionally "seg").
    :return: Tuple(images, mask) where images has shape (C, H, W, D) and mask has shape (H, W, D) or is None.
    :raises FileNotFoundError: If the patient directory does not exist.
    :raises RuntimeError: If a modality image or mask cannot be loaded.
    """
    # Checking if provided patient directory truly exists
    if not patient_path.exists():
        raise FileNotFoundError(f"[ERROR] Patient directory does not exist: {patient_path}")

    # Getting all possible modalities present in this directory tree
    modalities: list[str] = get_all_file_types(str(patient_path))

    # Remove segmentation modality (images array should contain only input modalities)
    if "seg" in modalities:
        modalities.remove("seg")

    images_list: list[np.ndarray] = []

    # Load each modality volume and append to list
    for modality in modalities:
        file_path: Path = get_file_from_modality(patient_path, modality)

        try:
            itk_img = sitk.ReadImage(str(file_path))
            img_array: np.ndarray = sitk.GetArrayFromImage(itk_img)
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to load image '{file_path}': {e}")

        images_list.append(img_array)

    # Stack modalities -> (C, D, H, W) then reorder -> (C, H, W, D)
    images: np.ndarray = np.stack(images_list, axis=0).astype(np.float32)
    images = np.moveaxis(images, 1, -1)

    # Determine whether a segmentation file is present
    mask: np.ndarray | None = None
    has_seg: bool = any("seg" in f.lower() for f in os.listdir(patient_path))

    if has_seg:
        # Find segmentation file and load it
        mask_path: Path = get_file_from_modality(patient_dir=patient_path, modality="seg")
        try:
            mask_itk = sitk.ReadImage(str(mask_path))
            mask_array: np.ndarray = sitk.GetArrayFromImage(mask_itk)
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to load mask image '{mask_path}'.\n{e}")

        # Reorder (D, H, W) -> (H, W, D) and ensure integer dtype
        mask = np.moveaxis(mask_array, 0, -1).astype(np.uint8)

    return images, mask


def save_slices(images: np.ndarray, mask: np.ndarray | None, output_dir: Path) -> None:
    """
    Save per-slice NumPy files for a patient's multi-modal volume (and optional segmentation mask).

    For each slice index i along the depth dimension D, the function saves:
      - image slice: output_dir/slice_XXX.npy   with shape (C, H, W) and dtype float32
      - mask slice:  output_dir/mask_XXX.npy    with shape (1, H, W) and dtype uint8 (only if mask is provided)

    Notes:
      - This function assumes `images` is shaped as (C, H, W, D).
      - The mask (if provided) must be shaped as (H, W, D) and match the images spatial/depth dimensions.

    :param images: Combined modality volume with shape (C, H, W, D).
    :param mask: Optional segmentation volume with shape (H, W, D), or None.
    :param output_dir: Directory where slice_*.npy and mask_*.npy files will be written.
    :return: None
    :raises ValueError: If input shapes are not as expected or are inconsistent.
    :raises RuntimeError: If saving any slice fails.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Checking if dimensions of file (kept as-is to avoid changing behavior)
    if images.ndim not in (3, 4):
        raise ValueError(
            f"[ERROR] 'images' must have shape (height, width, depth) or (modality, height, width, depth), got {images.shape}"
        )

    # Getting dimensions of combined modalities (expected: (C, H, W, D))
    _, height, width, depth = images.shape

    # Validate mask shape if provided
    if mask is not None:
        if mask.ndim != 3:
            raise ValueError(f"[ERROR] mask must have shape (height, width, depth), got {mask.shape}")
        if mask.shape != (height, width, depth):
            raise ValueError(
                f"[ERROR] Mask shape {mask.shape} does not match images shape (height, width, depth)={height, width, depth}"
            )

    # Iterate over depth and save each slice
    for i in range(depth):
        # Save multi-modal image slice: (C, H, W)
        image_slice: np.ndarray = images[:, :, :, i].astype(np.float32)
        try:
            np.save(output_dir / f"slice_{i:03d}.npy", image_slice)
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to save image slice {i}: {e}")

        # Save corresponding mask slice if available
        if mask is not None:
            mask_slice: np.ndarray = mask[:, :, i].astype(np.uint8)

            # Reshape to (1, H, W) to keep a channel dimension consistent with training code
            mask_slice = mask_slice.reshape(1, mask_slice.shape[0], mask_slice.shape[1])

            try:
                np.save(output_dir / f"mask_{i:03d}.npy", mask_slice)
            except Exception as e:
                raise RuntimeError(f"[ERROR] Failed to save mask slice {i}.\n{e}")


def process_patient(patient_path: Path, output_dir: Path) -> None:
    """
    Convert a single patient's NIfTI volumes into per-slice NumPy files.

    The function:
      1) Creates a destination directory named after the patient folder.
      2) Loads all modalities (and optional mask) using `load_modalities`.
      3) Saves per-slice arrays using `save_slices`.

    :param patient_path: Path to the patient directory containing raw NIfTI files.
    :param output_dir: Directory where the patient's processed folder will be created.
    :return: None
    :raises FileNotFoundError: If the patient directory does not exist.
    :raises RuntimeError: If loading modalities or saving slices fails.
    """
    if not patient_path.exists():
        raise FileNotFoundError(f"[ERROR] Patient directory does not exist: {patient_path}")

    # Create a subdirectory for this patient under the processed output path
    patient_name: str = patient_path.name
    target_dir: Path = output_dir / patient_name
    os.makedirs(target_dir, exist_ok=True)

    # Load modalities and optional segmentation
    try:
        images: np.ndarray
        mask: np.ndarray | None
        images, mask = load_modalities(patient_path=patient_path)
    except Exception as e:
        raise RuntimeError(f"[ERROR] Failed to load modalities for patient '{patient_name}': {e}")

    # Save as per-slice .npy files
    try:
        save_slices(images=images, mask=mask, output_dir=target_dir)
    except Exception as e:
        raise RuntimeError(f"[ERROR] Failed to save slices for patient '{patient_name}'.\n{e}")


def process_split(split_name: str, raw_path: Path, processed_path: Path) -> None:
    """
    Process all patients in a given dataset split.

    The function expects the following structure:
        raw_path/
          split_name/
            patient_001/
            patient_002/
            ...

    Each patient directory is converted into per-slice NumPy files under:
        processed_path/
          split_name/
            patient_001/
            patient_002/
            ...

    :param split_name: Name of the split directory (e.g., "train", "val", "test").
    :param raw_path: Root path of the raw dataset.
    :param processed_path: Root path where processed outputs should be stored.
    :return: None
    :raises FileNotFoundError: If the split directory does not exist.
    :raises RuntimeError: If any patient processing fails.
    """
    split_raw: Path = raw_path / split_name
    split_processed: Path = processed_path / split_name

    if not split_raw.exists():
        raise FileNotFoundError(f"[ERROR] Split directory does not exist: {split_raw}")

    os.makedirs(split_processed, exist_ok=True)

    # Collect patient directories only
    patients: list[Path] = [p for p in split_raw.iterdir() if p.is_dir()]

    for patient_path in tqdm(patients, desc=f"Processing split '{split_name}'", leave=False):
        try:
            process_patient(patient_path=patient_path, output_dir=split_processed)
        except Exception as e:
            raise RuntimeError(
                f"[ERROR] Failed to process patient '{patient_path.name}' in split '{split_name}'.\n{e}"
            )


def prepare_dataset(raw_dir: str, processed_dir: str) -> None:
    """
    Prepare (preprocess) the entire dataset by converting raw NIfTI files into per-slice NumPy arrays.

    The function:
      - Discovers split subdirectories inside `raw_dir` (e.g., train/val/test).
      - For each split, processes all patient directories and writes outputs under `processed_dir`.

    :param raw_dir: Root directory containing raw dataset splits.
    :param processed_dir: Root directory where processed splits will be written.
    :return: None
    :raises RuntimeError: If processing any split fails.
    """
    raw_path: Path = Path(raw_dir)
    processed_path: Path = Path(processed_dir)
    os.makedirs(processed_path, exist_ok=True)

    # Discover all split directories under raw_path
    split_names: list[str] = [d.name for d in raw_path.iterdir() if d.is_dir()]

    for split in split_names:
        try:
            process_split(split_name=split, raw_path=raw_path, processed_path=processed_path)
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to process split '{split}'.\n{e}")
