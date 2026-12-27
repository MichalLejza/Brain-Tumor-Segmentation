from pathlib import Path

import numpy as np
import pytest

from segmentation.visualization import make_grid_figure_from_npy_folder


def test_grid_figure_is_saved(tmp_path: Path) -> None:
    for kind in ("mask", "ReLU", "SiLU", "ELU"):
        for slice_number in (70, 80):
            np.save(tmp_path / f"{kind}_{slice_number}.npy", np.random.rand(8, 8, 3))
    output: str = make_grid_figure_from_npy_folder(str(tmp_path), out_path=str(tmp_path / "out" / "grid.png"), dpi=50)
    assert Path(output).is_file()


def test_grid_figure_reports_missing_files(tmp_path: Path) -> None:
    for kind in ("mask", "ReLU", "SiLU"):
        np.save(tmp_path / f"{kind}_70.npy", np.zeros((8, 8)))
    with pytest.raises(FileNotFoundError, match="slice 70: missing ELU"):
        make_grid_figure_from_npy_folder(str(tmp_path), out_path=str(tmp_path / "grid.png"))
