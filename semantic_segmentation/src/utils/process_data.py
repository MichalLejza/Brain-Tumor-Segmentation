import os
import numpy as np
from numpy import ndarray, dtype
from tqdm import tqdm
from pathlib import Path
import SimpleITK as sitk
from image_utils import load_dataset_config, get_file_modality, get_all_file_types, get_file_from_modality
from typing import List, Dict, Tuple, Any


def load_modalities(patient_path: Path) -> tuple[ndarray[Any, dtype[Any]], ndarray[Any, dtype[Any]]] | tuple[
    ndarray[Any, dtype[Any]], None]:
    modalities: List[str] = get_all_file_types()
    if 'seg' in modalities:
        modalities.remove('seg')
    seg_mask_modality = 'seg'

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


    process_split('training', raw_root, processed_root)


from pathlib import Path
import numpy as np
from collections import Counter


def generate_shape_report(dataset_path: str):
    """
    Generuje raport kształtów plików .npy dla każdego splitu osobno.

    Args:
        dataset_path (str): ścieżka do processed/ (zawiera training, validation, testing)
    """
    dataset_path = Path(dataset_path)
    splits = ["training", "validation", "testing"]

    for split in splits:
        split_path = dataset_path / split
        if not split_path.exists():
            print(f"Split {split} nie istnieje, pomijam.")
            continue

        image_shapes_counter = Counter()
        mask_shapes_counter = Counter()
        total_patients = 0

        for patient_path in tqdm(split_path.iterdir(), desc=f"Processing {split}"):
            if not patient_path.is_dir():
                continue
            total_patients += 1

            image_files = sorted(patient_path.glob("slice_*.npy"))
            mask_files = sorted(patient_path.glob("mask_*.npy"))

            # Wczytanie i zliczenie wymiarów obrazów
            for img_file in image_files:
                img = np.load(img_file)
                image_shapes_counter[img.shape] += 1

            # Wczytanie i zliczenie wymiarów masek (jeśli istnieją)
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


if __name__ == '__main__':
    dataset_config = load_dataset_config()
    raw_dir: str = dataset_config['data']['raw']['raw_dir']
    processed_dir: str = dataset_config['data']['processed']['processed_dir']

    generate_shape_report(processed_dir)
    # prepare_dataset(raw_dir, processed_dir)