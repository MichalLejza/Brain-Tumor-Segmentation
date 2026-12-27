from pathlib import Path
from typing import Any

import numpy as np
import torch

from segmentation.config import TransformsConfig
from segmentation.data import Transforms
from segmentation.inference import Predictor
from segmentation.models import UNet


def test_model_is_switched_to_eval_mode(tiny_unet_kwargs: dict[str, Any]) -> None:
    model: UNet = UNet(**tiny_unet_kwargs).train()
    predictor: Predictor = Predictor(model=model, transforms=Transforms(TransformsConfig([])), device="cpu")
    assert not predictor.model.training


def test_predict_returns_label_map(predictor: Predictor) -> None:
    image: torch.Tensor = torch.randn(1, 4, 32, 32)
    prediction: torch.Tensor = predictor.predict(image)

    assert prediction.shape == (32, 32)
    assert prediction.device.type == "cpu"
    assert torch.equal(prediction, predictor.model(image).argmax(dim=1)[0])


def test_predict_patient_stacks_slices_into_volumes(predictor: Predictor, processed_split: Path) -> None:
    prediction, ground_truth = predictor.predict_patient(str(processed_split / "0"))
    assert prediction.shape == ground_truth.shape == (3, 32, 32)
    assert set(np.unique(ground_truth)) <= {0, 1, 2, 3}
