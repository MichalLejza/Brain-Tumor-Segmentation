from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from segmentation.training import load_data
from segmentation.visualization import plot_run_comparison


def test_plot_run_comparison_draws_one_line_per_run(tmp_path: Path, write_epoch: Callable[..., None]) -> None:
    for run in ("relu", "silu"):
        for epoch in (1, 2):
            write_epoch(tmp_path / run / "metrics", epoch, 0.5)
    histories: dict[str, dict[str, Any]] = {run: load_data(str(tmp_path / run)) for run in ("relu", "silu")}

    plot_run_comparison(histories, "mean", "loss", lower=False, name="Loss",
                        palette={"relu": "red", "silu": "blue"})
    axes: list[plt.Axes] = plt.gcf().axes
    assert [axis.get_title() for axis in axes] == ["Loss_train", "Loss_val"]
    assert all(len(axis.get_lines()) >= 2 for axis in axes)
    plt.close("all")
