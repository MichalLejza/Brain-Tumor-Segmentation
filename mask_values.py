from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.utils.image_utils import load_dataset_config

if __name__ == '__main__':
    config = load_dataset_config()
    data_path = config['data']['processed']['processed_dir']
    root = Path(data_path)

    if not root.exists():
        raise FileNotFoundError(f"Katalog nie istnieje: {root}")

    print(f"⏳ Szukam masek w: {root.resolve()}")

    # globalne statystyki
    global_counts = defaultdict(int)

    # przechowuje: filename → list unikalnych wartości
    mask_report = {}

    mask_files = list(root.rglob("mask_*.npy"))
    print(f"🔍 Znaleziono {len(mask_files)} masek")

    for mask_path in tqdm(mask_files):
        mask = np.load(mask_path)

        # flatten → unikalne wartości
        unique_vals, counts = np.unique(mask, return_counts=True)

        # zapisz do raportu
        mask_report[str(mask_path)] = list(unique_vals)

        # aktualizuj globalne statystyki
        for v, c in zip(unique_vals, counts):
            global_counts[int(v)] += int(c)

    # ======= WYDRUK WYNIKÓW =======
    print("\n===== 📊 GLOBALNE WYSTĄPIENIA WARTOŚCI =====")
    for v in sorted(global_counts.keys()):
        print(f"Wartość {v}: {global_counts[v]} pikseli")

