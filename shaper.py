from pathlib import Path
import numpy as np

def add_channel_dimension_to_masks(root_dir: Path):
    """
    Dodaje wymiar kanału (1, H, W) do wszystkich masek .npy,
    jeśli obecnie mają wymiar (H, W).
    """

    mask_files = list(root_dir.rglob("mask_*.npy"))
    print(f"Znaleziono {len(mask_files)} masek do sprawdzenia.")

    changed = 0
    unchanged = 0

    for mask_path in mask_files:
        mask = np.load(mask_path)

        # Maska ma poprawny wymiar → pomijamy
        if mask.ndim == 3:
            unchanged += 1
            continue

        # Maska 2D → dodajemy kanał
        if mask.ndim == 2:
            mask = np.expand_dims(mask, axis=0)  # → (1, H, W)
            np.save(mask_path, mask)
            changed += 1
        else:
            print(f"UWAGA: Nietypowy wymiar maski w {mask_path}: {mask.shape}")

    print("====================================")
    print(f"Maski poprawione: {changed}")
    print(f"Maski już poprawne: {unchanged}")
    print("====================================")

if __name__ == '__main__':
    add_channel_dimension_to_masks(Path("/home/michal/data/MRI/processed"))
