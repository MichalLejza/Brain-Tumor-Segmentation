from pydantic import BaseModel

class PatientListResponse(BaseModel):
    patients: list[int]


class PatientSlicesResponse(BaseModel):
    patient_id: int
    total_slices: int

class SliceResponse(BaseModel):
    patient_id: int
    slice_idx: int
    slice_base64: str
