from fastapi import APIRouter, Request
from src.api.schemas.inference import PredictRequest, PredictResponse, PredictPatientResponse
from src.api.services.inference import predict_slice
from src.api.services.data import get_slices_count

router = APIRouter()


@router.post("/predict")
def predict(request: Request, body: PredictRequest) -> PredictResponse:
    return predict_slice(
        model=request.app.state.model,
        device=request.app.state.device,
        transform_config=request.app.state.cfg,
        patient_id=body.patient_id,
        slice_idx=body.slice_idx,
    )


@router.post("/predict_patient")
def predict_patient(request: Request, body: PredictRequest) -> PredictPatientResponse:
    total = get_slices_count(body.patient_id)
    results = []

    for slice_idx in range(total):
        result = predict_slice(
            model=request.app.state.model,
            device=request.app.state.device,
            transform_config=request.app.state.cfg,
            patient_id=body.patient_id,
            slice_idx=slice_idx,
        )
        results.append(result)

    return PredictPatientResponse(
        patient_id=body.patient_id,
        total_slices=total,
        results=results
    )