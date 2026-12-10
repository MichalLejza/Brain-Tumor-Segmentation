from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from segmentation.config import TransformsConfig
from segmentation.inference import SegmentationInference
from segmentation.models import UNet

@pytest.fixture
def colors() -> dict[int, tuple[int, int, int]]:
    return {1: (0, 255, 0), 2: (255, 255, 0), 3: (255, 0, 0)}


@pytest.fixture
def weights(tiny_unet_kwargs: dict[str, Any], tmp_path: Path) -> tuple[Path, dict[str, torch.Tensor]]:
    model: UNet = UNet(**tiny_unet_kwargs)
    path: Path = tmp_path / "best.pt"
    torch.save(model.state_dict(), path)
    return path, model.state_dict()


@pytest.fixture
def inference(tiny_unet_kwargs: dict[str, Any], weights: tuple[Path, dict[str, torch.Tensor]],
              colors: dict[int, tuple[int, int, int]]) -> SegmentationInference:
    transforms: TransformsConfig = TransformsConfig([
        {"name": "ToTensor"},
        {"name": "Resize", "height": 32, "width": 32},
    ])
    return SegmentationInference(
        model=UNet(**tiny_unet_kwargs), model_path=str(weights[0]), device="cpu",
        class_colors=colors, transform_list=transforms,
    )


def test_loads_weights_and_switches_to_eval(
    inference: SegmentationInference,
    weights: tuple[Path, dict[str, torch.Tensor]],
) -> None:
    _path, expected = weights
    assert not inference.model.training
    state: dict[str, torch.Tensor] = inference.model.state_dict()
    assert all(torch.equal(state[key], expected[key]) for key in expected)


def test_predict_returns_label_map(inference: SegmentationInference) -> None:
    image: torch.Tensor = torch.randn(1, 4, 32, 32)
    prediction: torch.Tensor = inference.predict(image)

    assert prediction.shape == (32, 32)
    assert prediction.device.type == "cpu"
    assert torch.equal(prediction, inference.model(image).argmax(dim=1)[0])


def test_default_colors_are_used_when_none_given(tiny_unet_kwargs: dict[str, Any],
                                                weights: tuple[Path, dict[str, torch.Tensor]],
                                                colors: dict[int, tuple[int, int, int]]) -> None:
    default_inference: SegmentationInference = SegmentationInference(
        UNet(**tiny_unet_kwargs), str(weights[0]), "cpu", None, TransformsConfig([{"name": "ToTensor"}])
    )
    assert default_inference.class_colors == colors


def test_overlay_colors_only_labelled_pixels(inference: SegmentationInference,
                                             colors: dict[int, tuple[int, int, int]]) -> None:
    image: np.ndarray = np.full((32, 32), 0.5, dtype=np.float32)
    image[0, 0] = 0.0  # give min-max normalisation a range
    mask: np.ndarray = np.zeros((32, 32), dtype=np.int64)
    mask[10:20, 10:20] = 3

    overlay: np.ndarray = inference.overlay_mask(image, mask, alpha=1.0)

    assert overlay.shape == (32, 32, 3) and overlay.dtype == np.uint8
    assert (overlay[10:20, 10:20] == colors[3]).all()
    background: np.ndarray = overlay[25:, 25:]
    assert (background[..., 0] == background[..., 1]).all()  # still grayscale


def test_overlay_accepts_model_shaped_inputs(inference: SegmentationInference,
                                             colors: dict[int, tuple[int, int, int]]) -> None:
    """(1, C, H, W) image -> channel 2 is shown; (1, C, H, W) mask -> argmax."""
    image: np.ndarray = np.random.rand(1, 4, 32, 32).astype(np.float32)
    logits: np.ndarray = np.zeros((1, 4, 32, 32), dtype=np.float32)
    logits[0, 1, :16] = 1.0
    overlay: np.ndarray = inference.overlay_mask(image, logits, alpha=1.0)
    assert (overlay[:16] == colors[1]).all()


def test_visualize_series_saves_one_figure_per_slice(
    inference: SegmentationInference,
    processed_split: Path,
    tmp_path: Path,
) -> None:
    inference.visualize_series(str(processed_split / "0"), str(tmp_path / "figures"))
    saved: list[str] = sorted(path.name for path in (tmp_path / "figures" / "0").iterdir())
    assert saved == ["slice_000.png", "slice_001.png", "slice_002.png"]


def test_predict_patient_stacks_slices_into_volumes(inference: SegmentationInference, processed_split: Path) -> None:
    prediction, ground_truth = inference.predict_patient(str(processed_split / "0"))
    assert prediction.shape == ground_truth.shape == (3, 32, 32)
    assert set(np.unique(ground_truth)) <= {0, 1, 2, 3}


def test_predict_patient_pairs_masks_by_slice_index(inference: SegmentationInference, tmp_path: Path) -> None:
    """A missing mask in the middle must not shift later slices onto the wrong masks."""
    patient: Path = tmp_path / "p"
    patient.mkdir()
    for slice_index in (0, 1, 2):
        np.save(patient / f"slice_{slice_index:03d}.npy", np.random.rand(4, 32, 32).astype(np.float32))
        np.save(patient / f"mask_{slice_index:03d}.npy", np.full((1, 32, 32), slice_index, dtype=np.uint8))
    (patient / "mask_001.npy").unlink()

    _prediction, ground_truth = inference.predict_patient(str(patient))
    assert [int(ground_truth[depth, 0, 0]) for depth in range(2)] == [0, 2]


def test_evaluate_patients_reports_region_dice_per_patient(
    inference: SegmentationInference,
    processed_split: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def perfect(patient_path: str) -> tuple[np.ndarray, np.ndarray]:
        _prediction, ground_truth = SegmentationInference.predict_patient(inference, patient_path)
        return ground_truth, ground_truth

    monkeypatch.setattr(inference, "predict_patient", perfect)
    result: dict[str, Any] = inference.evaluate_patients([str(processed_split / "0"), str(processed_split / "1")])

    assert set(result["per_patient"]) == {"0", "1"}
    assert result["mean"] == {"WT": 1.0, "TC": 1.0, "ET": 1.0}


def test_evaluate_patients_averages_over_patients(
    inference: SegmentationInference,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    volumes: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "a": (np.array([[3, 3]]), np.array([[3, 3]])),  # perfect -> all regions 1.0
        "b": (np.array([[0, 0]]), np.array([[3, 3]])),  # missed  -> all regions 0.0
    }
    monkeypatch.setattr(inference, "predict_patient", lambda path: volumes[path.rsplit("/", 1)[-1]])
    result: dict[str, Any] = inference.evaluate_patients(["/x/a", "/x/b"])
    assert result["mean"] == {"WT": 0.5, "TC": 0.5, "ET": 0.5}
