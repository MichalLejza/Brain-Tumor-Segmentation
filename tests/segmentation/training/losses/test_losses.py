import pytest
import torch
import torch.nn.functional as F

from segmentation.training import CombinedLoss, DiceLoss, FocalLoss


def confident_logits(labels: torch.Tensor, num_classes: int, scale: float = 20.0) -> torch.Tensor:
    """Logits that put (almost) all probability on the given labels. labels: (B, H, W)."""
    return F.one_hot(labels, num_classes).permute(0, 3, 1, 2).float() * scale


@pytest.fixture
def labels() -> torch.Tensor:
    return torch.randint(0, 4, (2, 16, 16))


def test_dice_loss_exact_value() -> None:
    """Uniform prediction (p=0.5) on 4 pixels, one of which is foreground.

    intersection = 0.5, union = 4 * 0.5 + 1 = 3  ->  dice = 1/3, loss = 2/3
    """
    logits: torch.Tensor = torch.zeros(1, 2, 2, 2)
    target: torch.Tensor = torch.tensor([[[1, 0], [0, 0]]])
    loss: torch.Tensor = DiceLoss(eps=0.0)(logits, target)
    assert loss.item() == pytest.approx(2 / 3, abs=1e-6)


def test_dice_loss_is_zero_for_perfect_prediction(labels: torch.Tensor) -> None:
    loss: torch.Tensor = DiceLoss()(confident_logits(labels, 4), labels)
    assert loss.dim() == 0
    assert loss.item() == pytest.approx(0.0, abs=1e-4)


def test_dice_loss_is_one_for_completely_wrong_prediction(labels: torch.Tensor) -> None:
    wrong: torch.Tensor = (labels + 1) % 4
    loss: torch.Tensor = DiceLoss()(confident_logits(wrong, 4), labels)
    assert loss.item() == pytest.approx(1.0, abs=1e-4)


def test_dice_loss_averages_foreground_classes_only(labels: torch.Tensor) -> None:
    """Loss = mean over classes 1..C-1 of (1 - soft dice); class 0 is excluded."""
    logits: torch.Tensor = torch.randn(2, 4, 16, 16)
    probabilities: torch.Tensor = logits.softmax(dim=1)
    one_hot: torch.Tensor = F.one_hot(labels, 4).permute(0, 3, 1, 2).float()

    per_class: list[torch.Tensor] = [
        1 - (2 * (probabilities[:, class_index] * one_hot[:, class_index]).sum())
        / (probabilities[:, class_index].sum() + one_hot[:, class_index].sum())
        for class_index in range(1, 4)
    ]
    expected: torch.Tensor = torch.stack(per_class).mean()
    assert DiceLoss(eps=0.0)(logits, labels).item() == pytest.approx(expected.item(), rel=1e-6)


def test_dice_loss_is_differentiable(labels: torch.Tensor) -> None:
    logits: torch.Tensor = torch.randn(2, 4, 16, 16, requires_grad=True)
    DiceLoss()(logits, labels).backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0


def test_focal_loss_with_gamma_zero_equals_cross_entropy(labels: torch.Tensor) -> None:
    logits: torch.Tensor = torch.randn(2, 4, 16, 16)
    focal: torch.Tensor = FocalLoss(gamma=0.0)(logits, labels)
    assert focal.item() == pytest.approx(F.cross_entropy(logits, labels).item(), rel=1e-5)


def test_focal_loss_downweights_easy_pixels(labels: torch.Tensor) -> None:
    logits: torch.Tensor = torch.randn(2, 4, 16, 16)
    cross_entropy: torch.Tensor = F.cross_entropy(logits, labels)
    assert FocalLoss(gamma=2.0)(logits, labels) < cross_entropy
    assert FocalLoss(gamma=4.0)(logits, labels) < FocalLoss(gamma=2.0)(logits, labels)


def test_focal_loss_exact_value_single_pixel() -> None:
    """p_t = 0.5 for 2 classes with equal logits: CE = ln 2, focal = (1 - 0.5)^2 * ln 2."""
    logits: torch.Tensor = torch.zeros(1, 2, 1, 1)
    target: torch.Tensor = torch.tensor([[[1]]])
    loss: torch.Tensor = FocalLoss(gamma=2.0)(logits, target)
    assert loss.item() == pytest.approx(0.25 * torch.log(torch.tensor(2.0)).item(), rel=1e-6)


def test_focal_loss_is_near_zero_for_perfect_prediction(labels: torch.Tensor) -> None:
    assert FocalLoss()(confident_logits(labels, 4), labels).item() == pytest.approx(0.0, abs=1e-6)


def test_combined_loss_is_weighted_sum(labels: torch.Tensor) -> None:
    logits: torch.Tensor = torch.randn(2, 4, 16, 16)
    combined: CombinedLoss = CombinedLoss(eps=1e-6, gamma=2.0, dice_weight=0.6, focal_weight=0.4)

    expected: torch.Tensor = 0.6 * DiceLoss(1e-6)(logits, labels) + 0.4 * FocalLoss(2.0)(logits, labels)
    assert combined(logits, labels).item() == pytest.approx(expected.item(), rel=1e-6)


def test_combined_loss_accepts_channel_dim_in_mask(labels: torch.Tensor) -> None:
    """The dataloader yields masks as (B, 1, H, W); the loss must squeeze them."""
    logits: torch.Tensor = torch.randn(2, 4, 16, 16)
    loss_function: CombinedLoss = CombinedLoss()
    assert loss_function(logits, labels.unsqueeze(1)).item() == pytest.approx(loss_function(logits, labels).item())


def test_combined_loss_is_zero_for_perfect_prediction(labels: torch.Tensor) -> None:
    loss: torch.Tensor = CombinedLoss()(confident_logits(labels, 4), labels)
    assert loss.item() == pytest.approx(0.0, abs=1e-4)
