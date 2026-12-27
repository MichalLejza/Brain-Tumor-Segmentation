from collections.abc import Callable
from pathlib import Path
from typing import Any

from segmentation.training import load_data


def test_load_data_orders_epochs_numerically(tmp_path: Path, write_epoch: Callable[..., None]) -> None:
    for epoch, loss in ((10, 0.1), (2, 0.5), (1, 0.9)):
        write_epoch(tmp_path / "metrics", epoch, loss)
    history: dict[str, Any] = load_data(str(tmp_path))

    assert history["epoch"] == [1, 2, 10]
    assert history["val"]["mean"]["loss"] == [0.9, 0.5, 0.1]
    assert history["val"]["1"]["dice_score"] == [0.1, 0.1, 0.1]
    assert history["val"]["3"]["dice_score"] == [None, None, None]  # class absent from the files
