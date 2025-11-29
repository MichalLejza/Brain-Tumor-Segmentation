import os
import numpy as np

from collections import Counter
from pathlib import Path

from tqdm import tqdm

from src.utils.image_utils import load_dataset_config


def get_split_sizes(raw_dir: Path) -> None:
    """
    Analizuje strukturę danych w folderze RAW i zwraca statystyki dla każdego splitu (train/val/test).
    Zakłada strukturę:
        raw_dir/
            train/
            val/
            test/

    Zwraca słownik w formacie:
    {
        "train": {
            "patients": int,
            "slices": int,
            "masks": int
        },
        "val": {...},
        "test": {...}
    }

    :param raw_dir: Path do folderu RAW (zawiera train/val/test)
    :return: słownik statystyk
    """

    if not raw_dir.exists():
        raise FileNotFoundError(f"RAW directory not found: {raw_dir}")

    splits = ["training", "validation", "testing"]
    results: dict[str, dict] = {}

    for split in splits:
        split_path = raw_dir / split

        if not split_path.exists():
            # Jeśli split nie istnieje — wpisz zera
            results[split] = {"patients": 0, "slices": 0, "masks": 0}
            continue

        patient_dirs = [p for p in split_path.iterdir() if p.is_dir()]

        slice_count = 0
        mask_count = 0

        for patient_path in patient_dirs:
            # wszystkie slice_XXX.npy
            slice_files = list(patient_path.glob("slice_*.npy"))
            mask_files = list(patient_path.glob("mask_*.npy"))

            slice_count += len(slice_files)
            mask_count += len(mask_files)

        results[split] = {
            "patients": len(patient_dirs),
            "slices": slice_count,
            "masks": mask_count
        }
    print("===== Number of files per split =====")
    for split in splits:
        print(f'{split}: ')
        print(f'    {results[split]["patients"]} patients')
        print(f'    {results[split]["slices"]} slices')
        print(f'    {results[split]["masks"]} masks')
    print("======================================")


def get_global_mask_value_distribution(processed_data_dir: Path):
    """
      Przechodzi przez wszystkie maski w datasetcie (train/val/test)
      i wypisuje globalną dystrybucję wartości w maskach segmentacyjnych.

      :param processed_data_dir: główny folder processed/ zawierający train/val/test
      """

    if not processed_data_dir.exists():
        raise FileNotFoundError(f"Processed data directory not found: {processed_data_dir}")

    splits = ["training", "validation", "testing"]
    global_counts = {}  # np. {0: 1231232, 1: 23423, 2: 1234 ...}
    total_masks = 0

    print(f"🔍 Szukam masek w: {processed_data_dir}\n")

    for split in splits:
        split_dir = processed_data_dir / split
        if not split_dir.exists():
            print(f"⚠️ Split '{split}' nie istnieje — pomijam.\n")
            continue

        # znajdź wszystkie maski mask_XXX.npy
        mask_files = list(split_dir.rglob("mask_*.npy"))
        total_masks += len(mask_files)

        print(f"📁 Split '{split}': znaleziono {len(mask_files)} masek")
        for mask_path in tqdm(mask_files, desc=f"Processing {split}", leave=False):
            mask = np.load(mask_path)

            # bezpieczeństwo numeryczne
            if not np.isfinite(mask).all():
                print(f"⚠️ Ostrzeżenie: NaN/Inf w masce: {mask_path}")
                continue

            uniques, counts = np.unique(mask, return_counts=True)

            for u, c in zip(uniques, counts):
                u = int(u)
                if u not in global_counts:
                    global_counts[u] = 0
                global_counts[u] += int(c)

    print("\n===== 📊 GLOBAL DISTRIBUTION OF MASK VALUES =====")
    print(f"Przeanalizowano masek: {total_masks}\n")

    if not global_counts:
        print("Brak masek lub brak wartości do analizy.")
        return

    # ładne wypisanie posortowane po klasach
    total_pixels = sum(global_counts.values())

    for val in sorted(global_counts.keys()):
        count = global_counts[val]
        percent = (count / total_pixels) * 100
        print(f"Wartość {val}: {count:,} pikseli  ({percent:.2f}%)")

    print("\n===============================================\n")

def compute_mask_class_percentages(processed_data_dir: Path):
    pass

def compute_slice_types_statistics(processed_data_dir: Path):
    pass

def get_global_intensity_stats(processed_data_dir: Path):
    pass

def compute_modalities_intensity_stats(processed_data_dir: Path):
    pass

def compute_brain_fraction(slice_image: np.ndarray, mask: np.ndarray):
    pass

def compute_tumor_fraction(mask: np.ndarray):
    pass

def analyze_brain_fraction_distribution(processed_data_dir: Path):
    pass

def analyze_tumor_fraction_distribution(processed_data_dir: Path):
    pass

def count_patients_in_splits(raw_dir: Path):
    pass

def get_modalities_presence(patient_path: Path):
    pass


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
        print(f'{split}')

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

        print(f"Liczba pacjentów: {total_patients}")
        print("Obrazy:")
        for shape, count in image_shapes_counter.items():
            print(f"  Kształt {shape}: {count} plików")

        if mask_shapes_counter:
            print("\nMaski:")
            for shape, count in mask_shapes_counter.items():
                print(f"  Kształt {shape}: {count} plików")
        else:
            print("\nMaski: brak w tym splitcie")


from pathlib import Path
import numpy as np
from tqdm import tqdm
from collections import defaultdict

def analyze_mask_value_combinations(processed_data_dir: Path):
    """
    Analizuje wszystkie maski mask_XXX.npy i sprawdza,
    jakie kombinacje klas (unikalne wartości) występują
    w pojedynczych maskach.

    Przykład wyniku:
        Kombinacja (0, 2): 158,329 slajdów
        Kombinacja (0, 1, 4): 4,392 slajdów
        Kombinacja (0,): 120,393 slajdów

    :param processed_data_dir: główny folder processed (train/val/test)
    """

    if not processed_data_dir.exists():
        raise FileNotFoundError(f"Processed directory not found: {processed_data_dir}")

    print(f"🔍 Analizuję maski w: {processed_data_dir}\n")

    splits = ["training", "validation", "testing"]

    combination_counts = defaultdict(int)
    total_masks = 0

    for split in splits:
        split_dir = processed_data_dir / split
        if not split_dir.exists():
            continue

        mask_files = list(split_dir.rglob("mask_*.npy"))
        total_masks += len(mask_files)

        print(f"📁 Split '{split}': {len(mask_files)} masek")
        for mask_path in tqdm(mask_files, desc=f"Processing {split}", leave=False):
            mask = np.load(mask_path)

            # bezpieczeństwo
            if not np.isfinite(mask).all():
                print(f"⚠️ NaN/Inf w masce: {mask_path}")
                continue

            uniques = tuple(sorted(int(v) for v in np.unique(mask)))
            combination_counts[uniques] += 1

    # --- WYDRUK ---
    print("\n===== 📊 MASK VALUE COMBINATIONS =====")
    print(f"Przeanalizowano masek: {total_masks}\n")

    # posortuj malejąco po liczbie slajdów
    sorted_combos = sorted(combination_counts.items(), key=lambda x: x[1], reverse=True)

    for combo, count in sorted_combos:
        print(f"Kombinacja {combo}: {count:,} slajdów")

    print("\n=========================================\n")


if __name__ == '__main__':
    dataset_config = load_dataset_config()
    processed_dir: Path = Path(dataset_config['data']['processed']['processed_dir'])
    analyze_mask_value_combinations(processed_dir)