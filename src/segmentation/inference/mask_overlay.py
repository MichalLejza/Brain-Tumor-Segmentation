import cv2
import numpy as np

from segmentation.brats.mri_modalities import flair_channel
from segmentation.brats.tumor_labels import tumor_class_colors


def overlay_mask(image: np.ndarray, mask: np.ndarray, alpha: float = 0.4,
                 class_colors: dict[int, tuple[int, int, int]] | None = None) -> np.ndarray:
    """
    Draw the colored label map over a grayscale image.

    :param image: (H, W) image, or a (1, C, H, W) batch from which FLAIR is shown.
    :param mask: (H, W) or (1, H, W) labels, or (1, C, H, W) logits that are argmaxed.
    :param alpha: Opacity of the colors (0 shows only the image, 1 only the colors).
    :param class_colors: Class id -> RGB color (0-255); defaults to :func:`tumor_class_colors`.
    :return: uint8 RGB image of shape (H, W, 3).
    """
    if image.ndim == 4:
        image = image[0, flair_channel()]
    if mask.ndim == 4:
        mask = np.argmax(mask, axis=1).squeeze(0)
    if mask.ndim == 3:
        mask = mask.squeeze(0)

    display_image: np.ndarray = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    image_rgb: np.ndarray = cv2.cvtColor(display_image.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    overlay: np.ndarray = image_rgb.copy()
    for class_id, color in (class_colors or tumor_class_colors()).items():
        overlay[mask == class_id] = color
    return cv2.addWeighted(overlay, alpha, image_rgb, 1 - alpha, 0)
