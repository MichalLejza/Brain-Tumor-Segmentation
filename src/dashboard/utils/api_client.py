import requests
from requests.exceptions import ConnectionError, Timeout, RequestException
import os

BASE_URL = os.getenv("API_URL", "http://localhost:8000")


def _handle_response(response: requests.Response) -> dict:
    """Sprawdza status odpowiedzi i rzuca czytelny wyjątek przy błędzie."""
    try:
        response.raise_for_status()
        return response.json()
    except requests.HTTPError as e:
        raise RuntimeError(f"API error {response.status_code}: {response.text}") from e


def get_health() -> dict:
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        return _handle_response(response)
    except ConnectionError:
        raise RuntimeError("Cannot connect to API — is the server running on port 8000?")
    except Timeout:
        raise RuntimeError("API request timed out.")
    except RequestException as e:
        raise RuntimeError(f"Unexpected error: {e}") from e


def get_patients() -> list[int]:
    try:
        response = requests.get(f"{BASE_URL}/patients", timeout=5)
        return _handle_response(response)["patients"]
    except ConnectionError:
        raise RuntimeError("Cannot connect to API — is the server running on port 8000?")
    except Timeout:
        raise RuntimeError("API request timed out.")
    except RequestException as e:
        raise RuntimeError(f"Unexpected error: {e}") from e


def get_patient_slices(patient_id: int) -> int:
    try:
        response = requests.get(f"{BASE_URL}/patient/{patient_id}", timeout=5)
        return _handle_response(response)["total_slices"]
    except ConnectionError:
        raise RuntimeError("Cannot connect to API — is the server running on port 8000?")
    except Timeout:
        raise RuntimeError("API request timed out.")
    except RequestException as e:
        raise RuntimeError(f"Unexpected error: {e}") from e


def get_slice(patient_id: int, slice_idx: int) -> str:
    try:
        response = requests.get(f"{BASE_URL}/patient/{patient_id}/{slice_idx}", timeout=5)
        return _handle_response(response)["slice_base64"]
    except ConnectionError:
        raise RuntimeError("Cannot connect to API — is the server running on port 8000?")
    except Timeout:
        raise RuntimeError("API request timed out.")
    except RequestException as e:
        raise RuntimeError(f"Unexpected error: {e}") from e


def predict_slice(patient_id: int, slice_idx: int) -> dict:
    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            json={"patient_id": patient_id, "slice_idx": slice_idx},
            timeout=30
        )
        return _handle_response(response)
    except ConnectionError:
        raise RuntimeError("Cannot connect to API — is the server running on port 8000?")
    except Timeout:
        raise RuntimeError("Inference timed out — try a different slice.")
    except RequestException as e:
        raise RuntimeError(f"Unexpected error: {e}") from e


def predict_patient(patient_id: int) -> dict:
    try:
        response = requests.post(
            f"{BASE_URL}/predict_patient",
            json={"patient_id": patient_id, "slice_idx": 0},
            timeout=300
        )
        return _handle_response(response)
    except ConnectionError:
        raise RuntimeError("Cannot connect to API — is the server running on port 8000?")
    except Timeout:
        raise RuntimeError("Full patient inference timed out.")
    except RequestException as e:
        raise RuntimeError(f"Unexpected error: {e}") from e