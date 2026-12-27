from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk


def write_brats_case(case_dir: Path, case_id: str = "BraTS-GLI-00001-000",
                     with_seg: bool = True, scale: float = 1.0) -> dict[str, np.ndarray]:
    """
    Write a tiny BraTS-style case (depth 3, height 5, width 6) with the four modalities
    t1c, t1n, t2f, t2w and optionally a segmentation; returns the volumes as (D, H, W) arrays.
    """
    case_dir.mkdir(parents=True, exist_ok=True)
    volumes: dict[str, np.ndarray] = {}
    for modality_index, modality in enumerate(["t1c", "t1n", "t2f", "t2w"]):
        volume: np.ndarray = (np.random.rand(3, 5, 6) * 100 * scale + modality_index * 1000).astype(np.float32)
        sitk.WriteImage(sitk.GetImageFromArray(volume), str(case_dir / f"{case_id}-{modality}.nii.gz"))
        volumes[modality] = volume
    if with_seg:
        segmentation: np.ndarray = np.random.randint(0, 4, (3, 5, 6)).astype(np.uint8)
        sitk.WriteImage(sitk.GetImageFromArray(segmentation), str(case_dir / f"{case_id}-seg.nii.gz"))
        volumes["seg"] = segmentation
    return volumes


@pytest.fixture
def make_brats_case() -> Callable[..., dict[str, np.ndarray]]:
    """Factory fixture exposing `write_brats_case` to tests."""
    return write_brats_case
