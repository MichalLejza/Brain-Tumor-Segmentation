import os
import SimpleITK as sitk
import numpy as np

from pathlib import Path
from tqdm import tqdm

from src.utils.image_utils import get_all_file_types, get_file_from_modality


def load_modalities(patient_path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """

    """
    if not patient_path.exists():
        raise FileNotFoundError(f"[ERROR] Patient directory does not exist: {patient_path}")
    if not patient_path.is_dir():
        raise NotADirectoryError(f"[ERROR] Expected directory but got file: {patient_path}")

    modalities: list[str] = get_all_file_types()

    if "seg" in modalities:
        modalities.remove("seg")

    images_list: list[np.ndarray] = []
    shape_ref: tuple[int, int, int] | None = None

    for modality in modalities:
        try:
            file_path: Path = get_file_from_modality(patient_path, modality)
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to determine file path for modality '{modality}'.\n{e}")

        if not file_path.exists():
            raise FileNotFoundError(f"[ERROR] Missing modality '{modality}' in patient folder: {patient_path}")

        try:
            itk_img = sitk.ReadImage(str(file_path))
            img_array: np.ndarray = sitk.GetArrayFromImage(itk_img)
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to load image '{file_path}': {e}")

        if shape_ref is None:
            shape_ref = img_array.shape
        elif img_array.shape != shape_ref:
            raise ValueError(f"[ERROR] Inconsistent shape for modality '{modality}': {img_array.shape} vs expected {shape_ref}")

        images_list.append(img_array)

    images = np.stack(images_list, axis=0).astype(np.float32)
    # Move axis from (C, D, H, W) to (C, H, W, D)
    images = np.moveaxis(images, 1, -1)

    mask = None
    has_seg: bool = any("seg" in f.lower() for f in os.listdir(patient_path))

    if has_seg:
        mask_path: Path = get_file_from_modality(
            patient_dir=patient_path,
            modality="seg"
        )

        if not mask_path.exists():
            raise FileNotFoundError(f"[ERROR] Segmentation mask expected but not found: {mask_path}")

        try:
            mask_itk = sitk.ReadImage(str(mask_path))
            mask_array: np.ndarray = sitk.GetArrayFromImage(mask_itk)
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to load mask image '{mask_path}'.\n{e}")

        if shape_ref != mask_array.shape:
            raise ValueError(f"[ERROR] Inconsistent mask shape: {mask_array.shape} != {shape_ref}")

        # Mask shape: (D, H, W) → (H, W, D)
        mask = np.moveaxis(mask_array, 0, -1).astype(np.uint8)

    return images, mask


def save_slices(images: np.ndarray, mask: np.ndarray | None, output_dir: Path) -> None:
    """

    """
    try:
        os.makedirs(output_dir, exist_ok=True)
    except Exception as e:
        raise FileNotFoundError(f"[ERROR] Cannot create output directory '{output_dir}': {e}")

    if images.ndim not in (3, 4):
        raise ValueError(f"[ERROR] 'images' must have shape (height, width, depth) or (modality, height, width, depth), got {images.shape}")

    # Normalize to shape (C, height, width, depth)
    if images.ndim == 3:
        images = images[np.newaxis, ...]

    _, height, width, depth = images.shape

    if mask is not None:
        if mask.ndim != 3:
            raise ValueError(f"[ERROR] mask must have shape (height, width, depth), got {mask.shape}")
        if mask.shape != (height, width, depth):
            raise ValueError(f"[ERROR] Mask shape {mask.shape} does not match images shape (height, width, depth)={height, width, depth}")

    for i in range(depth):
        image_slice = images[:, :, :, i].astype(np.float32)
        try:
            np.save(output_dir / f"slice_{i:03d}.npy", image_slice)
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to save image slice {i}: {e}")

        if mask is not None:
            mask_slice = mask[:, :, i].astype(np.uint8)
            try:
                np.save(output_dir / f"mask_{i:03d}.npy", mask_slice)
            except Exception as e:
                raise RuntimeError(f"[ERROR] Failed to save mask slice {i}.\n{e}")


def process_patient(patient_path: Path, output_dir: Path) -> None:
    """
    Funkcja zbiera wszystkie modalności i opcjonalnie maski, tworzy docelowy folder pacjenta
    i zapisuje zdjęcia i maski za pomocą funkcji save_slices()
    """

    if not patient_path.exists():
        raise FileNotFoundError(f"[ERROR] Patient directory does not exist: {patient_path}")
    if not patient_path.is_dir():
        raise NotADirectoryError(f"[ERROR] Expected a directory but got file: {patient_path}")

    # Tworzenie folderu docelowego (pacjenta)
    patient_name: str = patient_path.name
    target_dir: Path = output_dir / patient_name
    os.makedirs(target_dir, exist_ok=True)

    # Zbiera wszystkie modalności jakie istnieją dla danego pacjenta
    try:
        images, mask = load_modalities(patient_path=patient_path)
    except Exception as e:
        raise RuntimeError(f"[ERROR] Failed to load modalities for patient '{patient_name}': {e}")

    # Zapisanie wszystkich przekrojów i masek w folderze docelowym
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
    Przetwarza folder wybranego splitu np. train, tworzy foldery pacjentów o takiej samej nazwie i
    dla każdego pacjenta, wywołuje funkcję process_patient()
    """

    split_raw: Path = raw_path / split_name   # Ścieżka źródłowa splitu
    split_processed: Path = processed_path / split_name   # Ścieżka docelowa splitu

    if not split_raw.exists():
        raise FileNotFoundError(f"[ERROR] Split directory does not exist: {split_raw}")
    if not split_raw.is_dir():
        raise NotADirectoryError(f"[ERROR] Expected directory but found file: {split_raw}")

    # Tworzymy folder docelowy
    os.makedirs(split_processed, exist_ok=True)
    # Tworzymy listę ścieżek, która każda zawiera folder pacjenta
    patients: list[Path] = [p for p in split_raw.iterdir() if p.is_dir()]

    if not patients:
        raise ValueError(f"[ERROR] No patient directories found inside {split_raw}")

    # Przetwarzamy każdy folder z pacjentami
    for patient_path in tqdm(patients, desc=f"Processing split '{split_name}'"):
        try:
            process_patient(
                patient_path=patient_path,
                output_dir=split_processed
            )
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to process patient '{patient_path.name}' in split '{split_name}'.\n{e}")


def prepare_dataset(raw_dir: str, processed_dir: str) -> None:
    """

    """
    raw_path = Path(raw_dir)

    if not raw_path.exists():
        raise FileNotFoundError(f"[ERROR] Raw dataset directory does not exist: {raw_path}")
    if not raw_path.is_dir():
        raise NotADirectoryError(f"[ERROR] Expected directory but got file: {raw_path}")

    # Tworzenie ścieżki docelowej
    processed_path: Path = Path(processed_dir)
    os.makedirs(processed_path, exist_ok=True)

    # Pobieranie nazw splitów ze ściezki źródłowej
    split_names: list[str] = [d.name for d in raw_path.iterdir() if d.is_dir()]

    # Pretwarzamy każdy split osobno
    for split in split_names:
        try:
            process_split(
                split_name=split,
                raw_path=raw_path,
                processed_path=processed_path
            )
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to process split '{split}'.\n{e}")
