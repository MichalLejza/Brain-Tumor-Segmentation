import numpy as np

from segmentation.brats import tumor_class_colors
from segmentation.inference import overlay_mask


def test_overlay_colors_only_labelled_pixels() -> None:
    image: np.ndarray = np.full((32, 32), 0.5, dtype=np.float32)
    image[0, 0] = 0.0  # give min-max normalisation a range
    mask: np.ndarray = np.zeros((32, 32), dtype=np.int64)
    mask[10:20, 10:20] = 3

    overlay: np.ndarray = overlay_mask(image, mask, alpha=1.0)

    assert overlay.shape == (32, 32, 3) and overlay.dtype == np.uint8
    assert (overlay[10:20, 10:20] == tumor_class_colors()[3]).all()
    background: np.ndarray = overlay[25:, 25:]
    assert (background[..., 0] == background[..., 1]).all()  # still grayscale


def test_overlay_accepts_model_shaped_inputs() -> None:
    """(1, C, H, W) image -> FLAIR is shown; (1, C, H, W) mask -> argmax."""
    image: np.ndarray = np.random.rand(1, 4, 32, 32).astype(np.float32)
    logits: np.ndarray = np.zeros((1, 4, 32, 32), dtype=np.float32)
    logits[0, 1, :16] = 1.0
    overlay: np.ndarray = overlay_mask(image, logits, alpha=1.0)
    assert (overlay[:16] == tumor_class_colors()[1]).all()


def test_custom_colors_replace_the_defaults() -> None:
    mask: np.ndarray = np.ones((8, 8), dtype=np.int64)
    overlay: np.ndarray = overlay_mask(np.random.rand(8, 8), mask, alpha=1.0, class_colors={1: (10, 20, 30)})
    assert (overlay == (10, 20, 30)).all()
