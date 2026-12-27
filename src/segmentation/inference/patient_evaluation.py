from pathlib import Path
from typing import Any

import numpy as np

from segmentation.inference.predictor import Predictor
from segmentation.metrics import brats_region_dice


def evaluate_patients(predictor: Predictor, patient_paths: list[str]) -> dict[str, dict[str, Any]]:
    """
    BraTS-style evaluation: tumor-region Dice per patient (whole volume), then averaged.

    :param predictor: Predictor holding the trained model.
    :param patient_paths: Patient directories to evaluate (e.g. every folder of the test split).
    :return: {
               "per_patient": {patient_name: {"WT": ..., "TC": ..., "ET": ...}, ...},
               "mean": {"WT": ..., "TC": ..., "ET": ...},
             }
    """
    per_patient: dict[str, dict[str, float]] = {}
    for patient_path in patient_paths:
        prediction, ground_truth = predictor.predict_patient(patient_path)
        per_patient[Path(patient_path).name] = brats_region_dice(prediction, ground_truth)["per_class"]

    regions: list[str] = list(next(iter(per_patient.values()), {}))
    mean: dict[str, float] = {
        region: float(np.mean([scores[region] for scores in per_patient.values()]))
        for region in regions
    }
    return {"per_patient": per_patient, "mean": mean}
