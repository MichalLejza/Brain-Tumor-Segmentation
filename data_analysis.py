import random

import numpy as np
from pathlib import Path
from tqdm import tqdm


def analyze_dataset(root_dir: Path):
    """
    Analizuje wszystkie slice'y i maski i zwraca statystyki:
    - ile slice'ów jest pustych (brak mózgu)
    - ile slice'ów ma mózg bez guza
    - ile slice'ów pokazuje guz
    """

    splits = ["training", "validation", "testing"]

    total_slices = 0
    empty_slices = 0
    brain_no_tumor = 0
    tumor_slices = 0

    for split in splits:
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

                # ---- 1. Czy slice jest PUSTY? ----
                brain_mask = np.any(image > 0, axis=0)  # (H, W)
                brain_fraction = brain_mask.mean()

                if brain_fraction == 0:
                    empty_slices += 1
                    continue

                # ---- 2. Czy jest guz? ----
                tumor_fraction = (mask > 0).mean()

                if tumor_fraction > 0:
                    tumor_slices += 1
                else:
                    brain_no_tumor += 1

    # ========= WYNIKI =========
    print("\n===== 📊 STATYSTYKI GLOBALNE =====")
    print(f"Łączna liczba slice'ów: {total_slices:,}")
    print(f"Puste slice'y (bez mózgu): {empty_slices:,}  ({empty_slices / total_slices * 100:.2f}%)")
    print(f"Slice'y z mózgiem BEZ guza: {brain_no_tumor:,}  ({brain_no_tumor / total_slices * 100:.2f}%)")
    print(f"Slice'y Z guzem: {tumor_slices:,}  ({tumor_slices / total_slices * 100:.2f}%)")


def analyze_brain_fraction_without_tumor(root_dir: Path):
    """
    Analizuje slice'y, na których jest mózg, ale nie ma guza.
    Zlicza, ile slice'ów ma brain_fraction w przedziałach 0–5%, 5–10%, ..., 45–50%.

    Args:
        root_dir (Path): katalog nadrzędny dla splitów (train/val/test)
    """

    splits = ["training", "testing"]

    # Przedziały: 0–5, 5–10, ..., 45–50 → 10 przedziałów
    bins = [(i, i+5) for i in range(0, 50, 5)]
    bin_counts = {f"{low}-{high}%": 0 for low, high in bins}

    total_checked = 0

    for split in splits:
        split_path = root_dir / split
        if not split_path.exists():
            print(f"[WARNING] Split '{split}' nie istnieje – pomijam.")
            continue

        print(f"\n🔍 Analiza brain_fraction (bez guza) w split: {split.upper()}")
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

    # ======= WYNIKI =======
    print("\n===== 📊 ROZKŁAD brain_fraction (mózg, brak guza) =====")
    print(f"Przeanalizowanych slice'ów: {total_checked:,}\n")

    for k, v in bin_counts.items():
        print(f"Brain {k:>7}: {v:,}  ({(v/total_checked * 100 if total_checked else 0):.2f}%)")


def remove_empty_slices(root_dir: Path) -> None:
    """
    Usuwa slice'y i maski, w których brain_fraction == 0,
    czyli nie ma absolutnie żadnego mózgu (kompletna czerń).

    root_dir/
        train/
        val/
        test/
    """

    splits = ["training", "testing"]

    removed = 0
    total = 0

    for split in splits:
        split_path = root_dir / split
        if not split_path.exists():
            continue

        print(f"\n🧹 Usuwanie pustych slice'ów w: {split.upper()}")

        for patient_dir in tqdm([p for p in split_path.iterdir() if p.is_dir()]):
            mask_files = sorted(patient_dir.glob("mask_*.npy"))

            for mask_file in mask_files:
                slice_idx = mask_file.stem.split("_")[1]
                slice_file = patient_dir / f"slice_{slice_idx}.npy"

                if not slice_file.exists():
                    continue

                total += 1

                image = np.load(slice_file)
                brain_mask = np.any(image > 0, axis=0)
                brain_fraction = brain_mask.mean()

                if brain_fraction == 0:
                    # 🔥 usuwamy parę slice + mask
                    mask_file.unlink()
                    slice_file.unlink()
                    removed += 1

    print(f"\n✔ Usunięto {removed:,} pustych slice'ów (z {total:,})")

def reduce_brain_fraction_slices(root_dir: Path, keep_per_bin: int = 200):
    """
    Redukuje liczbę slice'ów bez guza i z brain_fraction < 20%.
    Dla każdego binu 0–5%, 5–10%, 10–15%, 15–20% zostawia tylko `keep_per_bin` slice'ów.

    Slice'y z guzem — zostają ZAWSZE.
    Slice'y z brain_fraction >= 20% — zostają ZAWSZE.

    Usuwa maskę i slice parami.
    """

    bins = [(0, 5), (5, 10), (10, 15), (15, 20)]
    collected = {f"{low}-{high}": [] for low, high in bins}

    splits = ["training"]

    print("\n🔍 Zbieranie slice'ów do redukcji...")

    # =============================
    # 1. ZBIERANIE KANDYDATÓW
    # =============================
    for split in splits:
        split_path = root_dir / split
        if not split_path.exists():
            continue

        for patient_dir in tqdm([p for p in split_path.iterdir() if p.is_dir()],
                                desc=f"Scanning {split}"):
            mask_files = sorted(patient_dir.glob("mask_*.npy"))

            for mask_file in mask_files:
                idx = mask_file.stem.split("_")[1]
                slice_file = patient_dir / f"slice_{idx}.npy"

                if not slice_file.exists():
                    continue

                mask = np.load(mask_file)
                image = np.load(slice_file)

                # Oblicz brain_fraction
                brain_mask = np.any(image > 0, axis=0)
                brain_fraction = brain_mask.mean() * 100

                # Guz → zostawiamy zawsze
                if np.any(mask > 0):
                    continue

                # Mózg >= 20% → zostawiamy zawsze
                if brain_fraction >= 20:
                    continue

                # Mózg < 20% — kandyduje do redukcji
                for low, high in bins:
                    if low <= brain_fraction < high:
                        collected[f"{low}-{high}"].append((slice_file, mask_file))
                        break

    # =============================
    # 2. REDUKCJA W KAŻDYM BINIE
    # =============================
    removed_total = 0

    print("\n🗂 Redukcja slice'ów w binach 0–20%")

    for key, items in collected.items():
        print(f"\n➡ Bin {key}%: znaleziono {len(items)} slice'ów")

        if len(items) <= keep_per_bin:
            print("   Liczba slice'ów <= limit — nic nie usuwam.")
            continue

        # wybierz losowe slice’y do ZACHOWANIA
        keep = set(random.sample(items, keep_per_bin))

        # reszta do usunięcia
        for slice_file, mask_file in items:
            if (slice_file, mask_file) not in keep:
                slice_file.unlink()
                mask_file.unlink()
                removed_total += 1

        print(f"   Usunięto {len(items) - keep_per_bin} slice'ów.")

    print(f"\n✔ Łącznie usunięto {removed_total:,} slice'ów w filtracji 0–20%.")

if __name__ == '__main__':
    root = Path("/home/michal/data/MRI/processed")
    analyze_dataset(root)



