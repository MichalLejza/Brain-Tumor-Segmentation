from pathlib import Path
from typing import Any

import numpy as np
import pytest

from segmentation.inference import Predictor, evaluate_patients


def test_evaluate_patients_reports_region_dice_per_patient(
    predictor: Predictor,
    processed_split: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def perfect(patient_path: str) -> tuple[np.ndarray, np.ndarray]:
        _prediction, ground_truth = Predictor.predict_patient(predictor, patient_path)
        return ground_truth, ground_truth

    monkeypatch.setattr(predictor, "predict_patient", perfect)
    result: dict[str, Any] = evaluate_patients(predictor, [str(processed_split / "0"), str(processed_split / "1")])

    assert set(result["per_patient"]) == {"0", "1"}
    assert result["mean"] == {"WT": 1.0, "TC": 1.0, "ET": 1.0}


def test_evaluate_patients_averages_over_patients(
    predictor: Predictor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    volumes: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "a": (np.array([[3, 3]]), np.array([[3, 3]])),  # perfect -> all regions 1.0
        "b": (np.array([[0, 0]]), np.array([[3, 3]])),  # missed  -> all regions 0.0
    }
    monkeypatch.setattr(predictor, "predict_patient", lambda path: volumes[path.rsplit("/", 1)[-1]])
    result: dict[str, Any] = evaluate_patients(predictor, ["/x/a", "/x/b"])
    assert result["mean"] == {"WT": 0.5, "TC": 0.5, "ET": 0.5}
