from pathlib import Path
import numpy as np
import base64
import io
from PIL import Image
from src.api.config import settings

DATA_PATH = Path(settings.data_path)

def get_patients() -> list[int]:
    patient_id: list[int] = []

    for patient_file in DATA_PATH.glob('*'):
        patient_id.append(int(patient_file.name))

    return patient_id

def get_slices_count(patient_id: int) -> int:
    patient_path = DATA_PATH / str(patient_id)
    slices_count: int = 0
    for file in patient_path.glob('*'):
        if file.name.startswith('slice'):
            slices_count += 1
    return slices_count

def load_slice(patient_id: int, slice_idx: int) -> tuple[np.ndarray, np.ndarray]:
    slice_file_name = f"slice_{slice_idx:03d}.npy"
    mask_file_name = f"mask_{slice_idx:03d}.npy"
    slice_file_path = DATA_PATH / str(patient_id) / slice_file_name
    mask_file_path = DATA_PATH / str(patient_id) / mask_file_name

    return np.load(slice_file_path), np.load(mask_file_path)

def array_to_base_64(array: np.ndarray) -> str:
    image = Image.fromarray(array)
    buffer = io.BytesIO()
    image.save(buffer, format="png")
    buffer.seek(0)
    encoded_image = base64.b64encode(buffer.read())
    return encoded_image.decode("utf-8")
