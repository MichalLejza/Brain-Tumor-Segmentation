
import os
import numpy as np

from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm

from src.utils.image_utils import load_dataset_config


def analyze_classes_per_split(dataset_root):
    splits = ["training", "validation", "testing"]
    result = {}

    for split in splits:
        split_path = os.path.join(dataset_root, split)
        classes = set()

        for patient in os.listdir(split_path):
            patient_dir = os.path.join(split_path, patient)

            mask_files = sorted(
                f for f in os.listdir(patient_dir) if f.startswith("mask_") and f.endswith(".npy")
            )

            for mf in mask_files:
                mask = np.load(os.path.join(patient_dir, mf))
                classes.update(np.unique(mask).tolist())

        result[split] = classes

        print(f"\n===== {split.upper()} =====")
        print(f"Występujące klasy: {sorted(classes)}")


def count_mask_types(root_dir: Path):
    splits = ["training", "testing"]

    for split in splits:
        total_slices = 0
        empty_slices = 0
        brain_no_tumor = 0
        tumor_slices = 0

        split_path = root_dir / split
        if not split_path.exists():
            print(f"[WARNING] Split '{split}' nie istnieje — pomijam.")
            continue

        print(f"\n🔍 Analiza splitu: {split.upper()}")
        patients = [p for p in split_path.iterdir() if p.is_dir()]

        for patient_dir in tqdm(patients, desc=f"Processing {split}"):
            mask_files = sorted(patient_dir.glob("mask_*.npy"))

            for mask_file in mask_files:
                slice_idx = mask_file.stem.split("_")[1]
                slice_file = patient_dir / f"slice_{slice_idx}.npy"

                if not slice_file.exists():
                    print(f"[ERROR] Brakuje slice'a dla maski: {mask_file}")
                    continue

                mask = np.load(mask_file)
                image = np.load(slice_file)

                total_slices += 1

                brain_mask = np.any(image > 0, axis=0)  # (H, W)
                brain_fraction = brain_mask.mean()

                if brain_fraction == 0:
                    empty_slices += 1
                    continue

                tumor_fraction = (mask > 0).mean()

                if tumor_fraction > 0:
                    tumor_slices += 1
                else:
                    brain_no_tumor += 1

        print(f"\n===== {split} =====")
        print(f"Łączna liczba slice'ów: {total_slices:,}")
        print(f"Puste slice'y (bez mózgu): {empty_slices:,}  ({empty_slices / total_slices * 100:.2f}%)")
        print(f"Slice'y z mózgiem BEZ guza: {brain_no_tumor:,}  ({brain_no_tumor / total_slices * 100:.2f}%)")
        print(f"Slice'y Z guzem: {tumor_slices:,}  ({tumor_slices / total_slices * 100:.2f}%)")


def brain_occupancy_histogram(root_dir: Path):
    splits = ["training", "testing"]

    bins = [(i, i + 5) for i in range(0, 100, 5)]

    for split in splits:
        bin_counts = {f"{low}-{high}%": 0 for low, high in bins}

        total_checked = 0

        split_path = root_dir / split
        if not split_path.exists():
            print(f"[WARNING] Split '{split}' nie istnieje – pomijam.")
            continue

        patients = [p for p in split_path.iterdir() if p.is_dir()]

        for patient_dir in tqdm(patients, desc=f"Processing {split}"):
            mask_files = sorted(patient_dir.glob("mask_*.npy"))

            for mask_file in mask_files:
                idx = mask_file.stem.split("_")[1]
                slice_file = patient_dir / f"slice_{idx}.npy"

                if not slice_file.exists():
                    print(f"[ERROR] Brakuje slice'a: {slice_file}")
                    continue

                mask = np.load(mask_file)
                image = np.load(slice_file)

                # 1. Czy jest mózg?
                brain_mask = np.any(image > 0, axis=0)  # (H, W)
                brain_fraction = brain_mask.mean()

                if brain_fraction == 0:
                    continue  # brak mózgu → nas nie interesuje

                # 2. Czy jest guz?
                tumor_fraction = (mask > 0).mean()
                if tumor_fraction > 0:
                    continue  # slice z guzem → pomijamy

                # Slice z mózgiem, bez guza — analizujemy
                total_checked += 1

                # 3. Przypisanie do przedziału
                percent = brain_fraction * 100  # 0–100

                for low, high in bins:
                    if low <= percent < high:
                        bin_counts[f"{low}-{high}%"] += 1
                        break

        print(f"\n===== {split} =====")
        print(f"Przeanalizowanych slice'ów: {total_checked:,}\n")

        for k, v in bin_counts.items():
            print(f"Brain {k:>7}: {v:,}  ({(v / total_checked * 100 if total_checked else 0):.2f}%)")


def get_split_sizes(raw_dir: Path) -> None:
    if not raw_dir.exists():
        raise FileNotFoundError(f"RAW directory not found: {raw_dir}")

    splits = ["training", "testing"]
    results: dict[str, dict] = {}

    for split in splits:
        split_path = raw_dir / split

        if not split_path.exists():
            results[split] = {"patients": 0, "slices": 0, "masks": 0}
            continue

        patient_dirs = [p for p in split_path.iterdir() if p.is_dir()]

        slice_count = 0
        mask_count = 0

        for patient_path in patient_dirs:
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
    if not processed_data_dir.exists():
        raise FileNotFoundError(f"Processed data directory not found: {processed_data_dir}")

    splits = ["training", "validation", "testing"]
    total_masks = 0

    print(f"🔍 Szukam masek w: {processed_data_dir}\n")

    for split in splits:
        global_counts = {}
        split_dir = processed_data_dir / split
        if not split_dir.exists():
            print(f"Split '{split}' nie istnieje — pomijam.\n")
            continue

        mask_files = list(split_dir.rglob("mask_*.npy"))
        total_masks += len(mask_files)

        print(f"Split '{split}': znaleziono {len(mask_files)} masek")
        for mask_path in tqdm(mask_files, desc=f"Processing {split}", leave=False):
            mask = np.load(mask_path)

            if not np.isfinite(mask).all():
                print(f"⚠️ Ostrzeżenie: NaN/Inf w masce: {mask_path}")
                continue

            uniques, counts = np.unique(mask, return_counts=True)

            for u, c in zip(uniques, counts):
                u = int(u)
                if u not in global_counts:
                    global_counts[u] = 0
                global_counts[u] += int(c)
        total_pixels = sum(global_counts.values())
        for val in sorted(global_counts.keys()):
            count = global_counts[val]
            percent = (count / total_pixels) * 100
            print(f"Wartość {val}: {count:,} pikseli  ({percent:.2f}%)")
        print("\n===============================================\n")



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

def analyze_mask_value_combinations(processed_data_dir: Path):
    if not processed_data_dir.exists():
        raise FileNotFoundError(f"Processed directory not found: {processed_data_dir}")

    splits = ["training", "validation", "testing"]

    combination_counts = defaultdict(int)
    total_masks = 0

    for split in splits:
        split_dir = processed_data_dir / split
        if not split_dir.exists():
            continue

        mask_files = list(split_dir.rglob("mask_*.npy"))
        total_masks += len(mask_files)

        print(f"Split '{split}': {len(mask_files)} masek")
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
