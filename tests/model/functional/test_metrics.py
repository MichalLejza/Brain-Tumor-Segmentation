import torch
import pytest

from src.model.functional.metrics import (
    dice_score,
    iou_score,
    recall,
    specificity,
    hd95
)


@pytest.fixture
def dummy_random_prediction():
    num_classes = 5
    height, width = 218, 182

    y_true = torch.randint(low=0, high=num_classes, size=(1, height, width))
    y_pred_labels = torch.nn.functional.one_hot(y_true, num_classes=num_classes).permute(0, 3, 1, 2)

    noise = torch.randint(low=0, high=100, size=(1, num_classes, height, width))
    mask_noise = noise < 20

    y_pred_labels[mask_noise] = torch.randint(
        low=0, high=num_classes,
        size=y_pred_labels[mask_noise].shape
    )

    return y_true, y_pred_labels, num_classes


@pytest.fixture
def dummy_perfect_prediction():
    num_classes = 5
    height, width = 218, 182

    y_true = torch.randint(low=0, high=num_classes, size=(1, height, width))
    y_pred_labels = torch.nn.functional.one_hot(y_true, num_classes=num_classes).permute(0, 3, 1, 2)

    return y_true, y_pred_labels, num_classes


def test_dice_random(dummy_random_prediction):
    y_true, y_pred, num_classes = dummy_random_prediction
    res = dice_score(y_pred, y_true, num_classes=num_classes)
    assert 0 <= res <= 1

def test_dice_perfect(dummy_perfect_prediction):
    y_true, y_pred, num_classes = dummy_perfect_prediction
    res = dice_score(y_pred, y_true, num_classes=num_classes)
    assert torch.isclose(res, torch.tensor(1.0), atol=1e-5)

def test_iou_random(dummy_random_prediction):
    y_true, y_pred, num_classes = dummy_random_prediction
    res = iou_score(y_pred, y_true, num_classes=num_classes)
    assert 0 <= res <= 1

def test_iou_perfect(dummy_perfect_prediction):
    y_true, y_pred, num_classes = dummy_perfect_prediction
    res = iou_score(y_pred, y_true, num_classes=num_classes)
    assert torch.isclose(res, torch.tensor(1.0), atol=1e-5)

def test_recall_random(dummy_random_prediction):
    y_true, y_pred, num_classes = dummy_random_prediction
    res = recall(y_pred, y_true, num_classes=num_classes)
    assert 0 <= res <= 1

def test_recall_perfect(dummy_perfect_prediction):
    y_true, y_pred, num_classes = dummy_perfect_prediction
    res = recall(y_pred, y_true, num_classes=num_classes)
    assert torch.isclose(res, torch.tensor(1.0), atol=1e-5)

def test_specificity_perfect(dummy_perfect_prediction):
    y_true, y_pred, num_classes = dummy_perfect_prediction
    res = specificity(y_pred, y_true, num_classes=num_classes)
    assert torch.isclose(res, torch.tensor(1.0), atol=1e-5)

def test_specificity_random(dummy_random_prediction):
    y_true, y_pred, num_classes = dummy_random_prediction
    res = specificity(y_pred, y_true, num_classes=num_classes)
    assert 0.0 <= res <= 1.0

def test_directed_hausdorff_random(dummy_random_prediction):
    y_true, y_pred, num_classes = dummy_random_prediction
    res = hd95(y_pred, y_true, num_classes=num_classes)
    assert 0 <= res

def test_directed_hausdorff_perfect(dummy_perfect_prediction):
    y_true, y_pred, num_classes = dummy_perfect_prediction
    res = hd95(y_pred, y_true, num_classes=num_classes)
    assert torch.isclose(res, torch.tensor(0.0), atol=1e-5)
