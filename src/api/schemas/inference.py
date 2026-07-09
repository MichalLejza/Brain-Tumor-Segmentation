from pydantic import BaseModel

class PredictRequest(BaseModel):
    patient_id: int
    slice_idx: int

class PredictResponse(BaseModel):
    patient_id: int
    slice_idx: int
    dice_score: float
    slice_base64: str
    gt_overlay_base64: str
    prediction_overlay_base64: str

class PredictPatientResponse(BaseModel):
    patient_id: int
    total_slices: int
    results: list[PredictResponse]
