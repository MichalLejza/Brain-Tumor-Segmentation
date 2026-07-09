from fastapi import APIRouter, Request
from src.api.schemas.patients import PatientListResponse, PatientSlicesResponse, SliceResponse
from src.api.services.data import get_patients, get_slices_count, load_slice, array_to_base_64
import cv2
import numpy as np

router = APIRouter()


@router.get("/patients")
def list_patients() -> PatientListResponse:
    patients = get_patients()
    return PatientListResponse(patients=patients)


@router.get("/patient/{patient_id}")
def patient_slices(patient_id: int) -> PatientSlicesResponse:
    total = get_slices_count(patient_id)
    return PatientSlicesResponse(patient_id=patient_id, total_slices=total)


@router.get("/patient/{patient_id}/{slice_idx}")
def get_slice(patient_id: int, slice_idx: int) -> SliceResponse:
    slice_arr, _ = load_slice(patient_id, slice_idx)

    vis = slice_arr[2]
    vis_norm = cv2.normalize(vis, None, 0, 255, cv2.NORM_MINMAX)
    vis_rgb = cv2.cvtColor(vis_norm.astype(np.uint8), cv2.COLOR_GRAY2RGB)

    return SliceResponse(
        patient_id=patient_id,
        slice_idx=slice_idx,
        slice_base64=array_to_base_64(vis_rgb)
    )