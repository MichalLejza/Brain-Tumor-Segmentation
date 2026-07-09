import requests

BASE_URL = f"http://localhost:8000"


def get_health() -> dict:
    response = requests.get(f"{BASE_URL}/health")
    response.raise_for_status()
    return response.json()


def get_patients() -> list[int]:
    response = requests.get(f"{BASE_URL}/patients")
    response.raise_for_status()
    return response.json()["patients"]


def get_patient_slices(patient_id: int) -> int:
    response = requests.get(f"{BASE_URL}/patient/{patient_id}")
    response.raise_for_status()
    return response.json()["total_slices"]


def get_slice(patient_id: int, slice_idx: int) -> str:
    response = requests.get(f"{BASE_URL}/patient/{patient_id}/{slice_idx}")
    response.raise_for_status()
    return response.json()["slice_base64"]


def predict_slice(patient_id: int, slice_idx: int) -> dict:
    response = requests.post(
        f"{BASE_URL}/predict",
        json={"patient_id": patient_id, "slice_idx": slice_idx}
    )
    response.raise_for_status()
    return response.json()


def predict_patient(patient_id: int) -> dict:
    response = requests.post(
        f"{BASE_URL}/predict_patient",
        json={"patient_id": patient_id, "slice_idx": 0}
    )
    response.raise_for_status()
    return response.json()