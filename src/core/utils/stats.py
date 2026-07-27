import os
import numpy as np
from tqdm import tqdm


def print_data_stats(root_dir: str):
    """
    Compute and print detailed statistics for a preprocessed MRI dataset.

    Iterates over ``train``, ``val``, and ``test`` subdirectories under ``root_dir``,
    collecting per-split counts of patients, slices, masks, pixel-class distributions,
    array shapes, intensity ranges, and brain/tumor coverage histograms.

    :param root_dir: Path to the dataset root directory containing ``train/``, ``val/``, and ``test/`` splits.
    :raises FileNotFoundError: If ``root_dir`` does not exist.
    """
    if not os.path.exists(root_dir):
        raise FileNotFoundError(f"[ERROR] Directory '{root_dir}' does not exist.")

    patients_number: dict[str, int] = {'train': 0, 'val': 0, 'test': 0}
    slices_number: dict[str, int] = {'train': 0, 'val': 0, 'test': 0}
    masks_number: dict[str, int] = {'train': 0, 'val': 0, 'test': 0}

    mask_values_percentages: dict[str, dict[int, int]] = {'train': {}, 'val': {}, 'test': {}}
    number_of_pixels: dict[str, int] = {'train': 0, 'val': 0, 'test': 0}

    slices_shape: dict[str, dict[tuple, int]] = {'train': {}, 'val': {}, 'test': {}}
    masks_shape: dict[str, dict[tuple, int]] = {'train': {}, 'val': {}, 'test': {}}

    min_max_values_in_slices: dict[str, list[float]] = {'train': [10.0, 0.0], 'val': [10.0, 0.0], 'test': [10.0, 0.0]}
    existing_classes: dict[str, set[int]] = {'train': set(), 'val': set(), 'test': set()}

    all_black_slices_number: dict[str, int] = {'train': 0, 'val': 0, 'test': 0}
    brain_no_tumor_slices_number: dict[str, int] = {'train': 0, 'val': 0, 'test': 0}
    tumor_slices_number: dict[str, int] = {'train': 0, 'val': 0, 'test': 0}

    brain_slice_percent: dict[str, dict[str, int]] = {'train': {}, 'val': {}, 'test': {}}
    tumor_slice_percent: dict[str, dict[str, int]] = {'train': {}, 'val': {}, 'test': {}}
    bins = [(i, i + 5) for i in range(0, 100, 5)]

    split_names: list[str] = ['val', 'train', 'test']

    for split in split_names:
        split_path = os.path.join(root_dir, split)
        brain_slice_percent[split] = {f"{low}-{high}%": 0 for low, high in bins}
        tumor_slice_percent[split] = {f"{low}-{high}%": 0 for low, high in bins}

        for patient in tqdm(os.listdir(split_path), leave=False):
            patient_path = os.path.join(split_path, patient)
            patients_number[split] += 1

            mask_files = sorted(f for f in os.listdir(patient_path) if f.startswith("mask_") and f.endswith(".npy"))
            slice_files = sorted(f for f in os.listdir(patient_path) if f.startswith("slice_") and f.endswith(".npy"))
            slices_number[split] += len(slice_files)
            masks_number[split] += len(mask_files)

            for slice, mask in zip(slice_files, mask_files):
                mask_content = np.load(os.path.join(patient_path, mask))
                slice_content = np.load(os.path.join(patient_path, slice))
                existing_classes[split].update(np.unique(mask_content).tolist())

                unique_values, counts = np.unique(mask_content, return_counts=True)
                results = dict(zip(unique_values, counts))
                for u, c in results.items():
                    u = int(u)
                    number_of_pixels[split] += int(c)
                    if u in mask_values_percentages[split]:
                        mask_values_percentages[split][u] += int(c)
                    else:
                        mask_values_percentages[split][u] = int(c)

                if mask_content.shape in masks_shape[split]:
                    masks_shape[split][mask_content.shape] += 1
                else:
                    masks_shape[split][mask_content.shape] = 1
                if slice_content.shape in slices_shape[split]:
                    slices_shape[split][slice_content.shape] += 1
                else:
                    slices_shape[split][slice_content.shape] = 1

                slice_max = np.max(slice_content)
                slice_min = np.min(slice_content)

                brain_mask = np.any(slice_content > 0, axis=0)  # (H, W)
                brain_fraction = brain_mask.mean()
                tumor_fraction = (mask_content > 0).mean()

                if brain_fraction > 0:
                    percent = brain_fraction * 100
                    for low, high in bins:
                        if low <= percent < high:
                            brain_slice_percent[split][f"{low}-{high}%"] += 1
                            break
                if tumor_fraction > 0:
                    percent = tumor_fraction * 100
                    for low, high in bins:
                        if low <= percent < high:
                            tumor_slice_percent[split][f"{low}-{high}%"] += 1
                            break

                if min_max_values_in_slices[split][0] > slice_min:
                    min_max_values_in_slices[split][0] = slice_min
                if min_max_values_in_slices[split][1] <= slice_max:
                    min_max_values_in_slices[split][1] = slice_max

                brain_mask = np.any(slice_content > 0, axis=0)
                brain_fraction = brain_mask.mean()
                if brain_fraction == 0:
                    all_black_slices_number[split] += 1

                tumor_fraction = (mask_content > 0).mean()
                if tumor_fraction > 0:
                    tumor_slices_number[split] += 1
                if tumor_fraction == 0 and brain_fraction > 0:
                    brain_no_tumor_slices_number[split] += 1

    print("\n" + "=" * 60)
    print("                 DATASET STATISTICS")
    print("=" * 60)
    for split in split_names:
        print(f"                       {split.upper()}")
        print(f"Number of patients:    {patients_number[split]}")
        print(f"Number of slices:    {slices_number[split]}")
        print(f"Number of masks:    {masks_number[split]}")
        print(f"Slices Shapes:")
        for shape, count in slices_shape[split].items():
            print(f"   {shape}: {count}")
        print(f"Masks Shapes:")
        for shape, count in masks_shape[split].items():
            print(f"   {shape}: {count}")
        print(f"Min and max values in slices:")
        print(f"   min:    {min_max_values_in_slices[split][0]}")
        print(f"   max:    {min_max_values_in_slices[split][1]}")
        print(f"Existing classes:    {existing_classes[split]}")
        print(f"Number of all black images:    {all_black_slices_number[split]}")
        print(f"Number of images with brain but no tumor:    {brain_no_tumor_slices_number[split]}")
        print(f"Number of all images with tumor:    {tumor_slices_number[split]}")
        print(f"Number of pixels i masks: ")
        for u, c in mask_values_percentages[split].items():
            print(f"    {u}: {c} ({c / (number_of_pixels[split]) * 100:.2f}%)")
        print(f"\nSplit of brain percentage:")
        for k, v in brain_slice_percent[split].items():
            print(f"Brain       {k:>7}: {v:,}  ({(v / slices_number[split] * 100 if slices_number[split] else 0):.2f}%)")
        print(f"\nSplit of tumor percentage:")
        for k, v in tumor_slice_percent[split].items():
            print(f"Tumor       {k:>7}: {v:,}  ({(v / slices_number[split] * 100 if slices_number[split] else 0):.2f}%)")
        print("=" * 60)
