from pathlib import Path
from typing import Any

from segmentation.inference import Predictor
from segmentation.visualization import save_slice_mask_images, save_slice_overview_grids, visualize_series


def test_overview_grids_skip_short_volumes(tmp_path: Path, make_patient: Any) -> None:
    make_patient(tmp_path / "samples" / "long", slice_count=100, size=(8, 8))
    make_patient(tmp_path / "samples" / "short", slice_count=5, size=(8, 8))
    save_slice_overview_grids(tmp_path / "samples", tmp_path / "grids", file_prefix="mask_", channel=0)
    assert sorted(path.name for path in (tmp_path / "grids").iterdir()) == ["long_0.png"]


def test_slice_mask_images_one_per_slice(processed_split: Path, tmp_path: Path) -> None:
    save_slice_mask_images(processed_split / "1", tmp_path / "pairs")
    assert sorted(path.name for path in (tmp_path / "pairs").iterdir()) == ["0.png", "1.png"]


def test_visualize_series_saves_one_figure_per_slice(
    predictor: Predictor,
    processed_split: Path,
    tmp_path: Path,
) -> None:
    visualize_series(predictor, str(processed_split / "0"), str(tmp_path / "figures"))
    saved: list[str] = sorted(path.name for path in (tmp_path / "figures" / "0").iterdir())
    assert saved == ["slice_000.png", "slice_001.png", "slice_002.png"]
