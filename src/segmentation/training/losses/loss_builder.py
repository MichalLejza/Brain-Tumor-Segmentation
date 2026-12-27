from torch import nn

from segmentation.config import LossConfig
from segmentation.training.losses.combined import CombinedLoss
from segmentation.training.losses.dice import DiceLoss
from segmentation.training.losses.focal import FocalLoss


def build_loss(loss_config: LossConfig) -> nn.Module:
    """
    Build a loss function module based on the provided loss configuration.

    Supported loss types (by `loss_config.type`):
      - "dice"      -> DiceLoss
      - "focal"     -> FocalLoss
      - "combined"  -> CombinedLoss (Dice + Focal with configurable weights)

    Notes:
      - Parameters are taken from `loss_config.types[loss_type]`.
      - For "combined", dice/focal internal params may be looked up from
        `loss_config.types["dice"]` and `loss_config.types["focal"]`.

    :param loss_config: Loss configuration object describing which loss to use and its parameters.
    :return: Loss module instance.
    :raises ValueError: If loss_config is missing or loss type is unknown.
    """
    if loss_config is None:
        raise ValueError("Loss configuration is missing.")

    loss_type: str = loss_config.type
    all_types: dict = loss_config.types
    loss_params: dict = all_types[loss_type]

    if loss_type == "dice":
        eps: float = float(loss_params.get("eps", 1e-6))
        return DiceLoss(eps=eps)

    elif loss_type == "focal":
        gamma: float = float(loss_params.get("gamma", 0.5))
        return FocalLoss(gamma=gamma)

    elif loss_type == "combined":
        dice_weight: float = float(loss_params.get("dice_weight", 0.5))
        focal_weight: float = float(loss_params.get("focal_weight", 0.5))

        # The combined loss takes eps and gamma from the standalone dice/focal blocks.
        dice_params: dict = all_types.get("dice", {})
        focal_params: dict = all_types.get("focal", {})

        eps: float = float(dice_params.get("eps", 1e-6))
        gamma: float = float(focal_params.get("gamma", 0.5))

        return CombinedLoss(
            eps=eps,
            gamma=gamma,
            dice_weight=dice_weight,
            focal_weight=focal_weight,
        )

    else:
        raise ValueError(f"Unknown loss type: {loss_config.type}")
