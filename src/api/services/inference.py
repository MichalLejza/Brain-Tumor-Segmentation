import cv2
import numpy as np
import torch
from src.core.config import TransformsConfig
from src.core.dataset_handler.transforms import Transforms
from src.core.model.functional.metrics import dice_score
from src.api.schemas.inference import PredictResponse
from src.api.services.data import load_slice, array_to_base_64


CLASS_COLORS = {
    1: (0, 255, 0),
    2: (255, 255, 0),
    3: (255, 0, 0),
}

def run_predict(
    model: torch.nn.Module,
    device: torch.device,
    slice_tensor: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        slice_tensor = slice_tensor.to(device)
        output = model(slice_tensor)
        prediction = torch.argmax(output, dim=1).squeeze(0).cpu()
        return output.cpu(), prediction

def build_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.4
) -> np.ndarray:
    image_norm = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    image_rgb = cv2.cvtColor(image_norm.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    overlay = image_rgb.copy()
    if mask.ndim == 3:
        mask = mask.squeeze(0)
    for class_id, color in CLASS_COLORS.items():
        overlay[mask == class_id] = color

    blended = cv2.addWeighted(overlay, alpha, image_rgb, 1 - alpha, 0)
    return blended

def predict_slice(
    model: torch.nn.Module,
    device: torch.device,
    transform_config: TransformsConfig,
    patient_id: int,
    slice_idx: int,
) -> PredictResponse:
    slice_arr, mask_arr = load_slice(patient_id, slice_idx)

    transforms = Transforms(transform_config)
    slice_tensor, mask_tensor = transforms(slice_arr, mask_arr)

    raw_output, pred_mask = run_predict(model, device, slice_tensor.unsqueeze(0))
    vis_image = slice_tensor[2].numpy()

    gt_overlay = build_overlay(vis_image, mask_tensor.numpy())
    pred_overlay = build_overlay(vis_image, pred_mask.numpy())

    dice = dice_score(
        predictions=raw_output,
        mask=mask_tensor.unsqueeze(0),
        num_classes=4
    )

    vis_norm = cv2.normalize(vis_image, None, 0, 255, cv2.NORM_MINMAX)
    vis_rgb = cv2.cvtColor(vis_norm.astype(np.uint8), cv2.COLOR_GRAY2RGB)

    return PredictResponse(
        patient_id=patient_id,
        slice_idx=slice_idx,
        dice_score=float(dice["mean"]),
        slice_base64=array_to_base_64(vis_rgb),
        gt_overlay_base64=array_to_base_64(gt_overlay),
        prediction_overlay_base64=array_to_base_64(pred_overlay),
    )
