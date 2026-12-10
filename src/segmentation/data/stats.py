import os
from collections import Counter
from typing import Any

import numpy as np
from tqdm import tqdm


def percent_bucket(fraction: float) -> str | None:
    """
    Name of the 5 % wide bucket a fraction falls into, e.g. 0.12 -> "10-15%".

    :return: None for 0 or for exactly 100 % (the last bucket is "95-100%", upper bound excluded).
    """
    percent: float = fraction * 100
    if fraction <= 0 or percent >= 100:
        return None
    lower: int = int(percent // 5) * 5
    return f"{lower}-{lower + 5}%"


def collect_split_stats(split_path: str) -> dict[str, Any]:
    """
    Gather statistics over every patient folder of one processed split.

    :param split_path: Folder with one subfolder of slice_XXX.npy / mask_XXX.npy files per patient.
    :return: Counts of patients, slices and masks, slice and mask shapes, intensity range,
             label pixel counts, slice categories and brain/tumor area histograms.
    """
    stats: dict[str, Any] = {
        "patients": 0, "slices": 0, "masks": 0,
        "slice_shapes": Counter(), "mask_shapes": Counter(), "label_pixels": Counter(),
        "min_value": float("inf"), "max_value": float("-inf"),
        "empty_slices": 0, "brain_without_tumor": 0, "with_tumor": 0,
        "brain_area": Counter(), "tumor_area": Counter(),
    }
    for patient in tqdm(os.listdir(split_path), leave=False):
        patient_path: str = os.path.join(split_path, patient)
        file_names: list[str] = sorted(os.listdir(patient_path))
        slice_files: list[str] = [name for name in file_names if name.startswith("slice_") and name.endswith(".npy")]
        mask_files: list[str] = [name for name in file_names if name.startswith("mask_") and name.endswith(".npy")]
        stats["patients"] += 1
        stats["slices"] += len(slice_files)
        stats["masks"] += len(mask_files)

        for slice_file, mask_file in zip(slice_files, mask_files):
            image: np.ndarray = np.load(os.path.join(patient_path, slice_file))
            mask: np.ndarray = np.load(os.path.join(patient_path, mask_file))
            stats["slice_shapes"][image.shape] += 1
            stats["mask_shapes"][mask.shape] += 1
            labels, counts = np.unique(mask, return_counts=True)
            stats["label_pixels"].update({int(label): int(count) for label, count in zip(labels, counts)})
            stats["min_value"] = min(stats["min_value"], float(image.min()))
            stats["max_value"] = max(stats["max_value"], float(image.max()))

            brain_fraction: float = float(np.any(image > 0, axis=0).mean())
            tumor_fraction: float = float((mask > 0).mean())
            stats["empty_slices"] += brain_fraction == 0
            stats["with_tumor"] += tumor_fraction > 0
            stats["brain_without_tumor"] += tumor_fraction == 0 and brain_fraction > 0
            for area_key, fraction in (("brain_area", brain_fraction), ("tumor_area", tumor_fraction)):
                bucket: str | None = percent_bucket(fraction)
                if bucket is not None:
                    stats[area_key][bucket] += 1
    return stats


def print_split_stats(split_name: str, stats: dict[str, Any]) -> None:
    """Print the statistics of one split as gathered by :func:`collect_split_stats`."""
    slice_count: int = stats["slices"]
    pixel_count: int = sum(stats["label_pixels"].values())
    print(f"                       {split_name.upper()}")
    print(f"Number of patients:    {stats['patients']}")
    print(f"Number of slices:    {slice_count}")
    print(f"Number of masks:    {stats['masks']}")
    for title, shape_key in (("Slices Shapes:", "slice_shapes"), ("Masks Shapes:", "mask_shapes")):
        print(title)
        for shape, count in stats[shape_key].items():
            print(f"   {shape}: {count}")
    print(f"Min and max values in slices:\n   min:    {stats['min_value']}\n   max:    {stats['max_value']}")
    print(f"Existing classes:    {set(stats['label_pixels'])}")
    print(f"Number of all black images:    {stats['empty_slices']}")
    print(f"Number of images with brain but no tumor:    {stats['brain_without_tumor']}")
    print(f"Number of all images with tumor:    {stats['with_tumor']}")
    print("Number of pixels in masks: ")
    for label, count in sorted(stats["label_pixels"].items()):
        print(f"    {label}: {count} ({count / max(pixel_count, 1) * 100:.2f}%)")
    for title, area_key in (("Brain", "brain_area"), ("Tumor", "tumor_area")):
        print(f"\nSplit of {title.lower()} percentage:")
        for lower in range(0, 100, 5):
            bucket: str = f"{lower}-{lower + 5}%"
            bucket_count: int = stats[area_key][bucket]
            share: float = bucket_count / slice_count * 100 if slice_count else 0.0
            print(f"{title:<12}{bucket:>7}: {bucket_count:,}  ({share:.2f}%)")
    print("=" * 60)


def print_data_stats(root_dir: str) -> None:
    """
    Print dataset statistics for the train, val and test splits under `root_dir`.

    :raises FileNotFoundError: If `root_dir` does not exist.
    """
    if not os.path.exists(root_dir):
        raise FileNotFoundError(f"Directory '{root_dir}' does not exist.")
    split_names: list[str] = ["train", "val", "test"]
    stats_by_split: dict[str, dict[str, Any]] = {
        split_name: collect_split_stats(os.path.join(root_dir, split_name)) for split_name in split_names
    }
    print("\n" + "=" * 60 + "\n                 DATASET STATISTICS\n" + "=" * 60)
    for split_name in split_names:
        print_split_stats(split_name, stats_by_split[split_name])
