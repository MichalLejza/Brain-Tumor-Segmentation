import pytest
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR

from src.core.config import (
    ModelConfig,
    ActivationConfig,
    LossConfig,
    MetricConfig,
    OptimizerConfig,
    SchedulerConfig,
)
from src.core.model.core.model import UNet
from src.core.model.functional.losses import DiceLoss, FocalLoss, CombinedLoss
from src.core.processes.builders import (
    build_model,
    build_loss,
    build_optimizer,
    build_metrics,
    build_scheduler,
)


@pytest.fixture
def model_config():
    return ModelConfig(
        input_channels=4,
        output_classes=4,
        encoder_channels=[32, 64],
        middle_channels=128,
        decoder_channels=[64, 32],
        initializer={"type": "he", "types": {"he": {}}},
        normalization={
            "type": "batch",
            "types": {"batch": {"eps": 1e-5, "momentum": 0.1}},
        },
        dropout={"rate": 0.0},
    )


@pytest.fixture
def activation_config():
    return ActivationConfig(
        encoder={"type": "relu", "types": {"relu": {"inplace": True}}},
        decoder={"type": "relu", "types": {"relu": {"inplace": True}}},
    )


@pytest.fixture
def simple_model(model_config, activation_config):
    return build_model(model_config, activation_config)


# ------------------------------------------------------------------ #
# build_model
# ------------------------------------------------------------------ #

def test_build_model_returns_unet(model_config, activation_config):
    model = build_model(model_config, activation_config)
    assert isinstance(model, UNet)


def test_build_model_has_required_components(model_config, activation_config):
    model = build_model(model_config, activation_config)
    assert hasattr(model, "encoder")
    assert hasattr(model, "middle")
    assert hasattr(model, "decoder")
    assert hasattr(model, "final_conv")


def test_build_model_forward_shape(model_config, activation_config):
    model = build_model(model_config, activation_config)
    x = torch.randn(1, 4, 64, 64)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 4, 64, 64)


def test_build_model_no_nan_output(model_config, activation_config):
    model = build_model(model_config, activation_config)
    model.eval()
    x = torch.randn(2, 4, 64, 64)
    with torch.no_grad():
        y = model(x)
    assert not torch.isnan(y).any()


def test_build_model_silu_activation(model_config):
    act = ActivationConfig(
        encoder={"type": "silu", "types": {"silu": {"inplace": True}}},
        decoder={"type": "silu", "types": {"silu": {"inplace": True}}},
    )
    model = build_model(model_config, act)
    assert isinstance(model, UNet)


# ------------------------------------------------------------------ #
# build_loss
# ------------------------------------------------------------------ #

def test_build_loss_dice():
    cfg = LossConfig(
        type="dice",
        types={"dice": {"eps": 1e-6}, "focal": {}, "combined": {}},
    )
    loss = build_loss(cfg)
    assert isinstance(loss, DiceLoss)


def test_build_loss_focal():
    cfg = LossConfig(
        type="focal",
        types={"dice": {}, "focal": {"gamma": 2.0}, "combined": {}},
    )
    loss = build_loss(cfg)
    assert isinstance(loss, FocalLoss)


def test_build_loss_combined():
    cfg = LossConfig(
        type="combined",
        types={
            "dice": {"eps": 1e-6},
            "focal": {"gamma": 2.0},
            "combined": {"dice_weight": 0.5, "focal_weight": 0.5},
        },
    )
    loss = build_loss(cfg)
    assert isinstance(loss, CombinedLoss)


def test_build_loss_unknown_type():
    cfg = LossConfig(type="unknown", types={"unknown": {}})
    with pytest.raises((ValueError, KeyError)):
        build_loss(cfg)


def test_build_loss_none_raises():
    with pytest.raises((ValueError, AttributeError)):
        build_loss(None)


def test_build_loss_dice_is_callable():
    cfg = LossConfig(type="dice", types={"dice": {"eps": 1e-6}, "focal": {}, "combined": {}})
    loss = build_loss(cfg)
    preds = torch.randn(1, 4, 32, 32)
    mask = torch.randint(0, 4, (1, 32, 32))
    result = loss(preds, mask)
    assert result.dim() == 0
    assert result >= 0


# ------------------------------------------------------------------ #
# build_optimizer
# ------------------------------------------------------------------ #

def test_build_optimizer_adam(simple_model):
    cfg = OptimizerConfig(
        type="adam",
        optimizers={"adam": {"lr": 1e-3, "weight_decay": 0.0, "betas": [0.9, 0.999]}},
    )
    opt = build_optimizer(simple_model, cfg)
    assert isinstance(opt, torch.optim.Adam)


def test_build_optimizer_sgd(simple_model):
    cfg = OptimizerConfig(
        type="sgd",
        optimizers={"sgd": {"lr": 1e-2, "momentum": 0.9, "weight_decay": 0.0}},
    )
    opt = build_optimizer(simple_model, cfg)
    assert isinstance(opt, torch.optim.SGD)


def test_build_optimizer_rmsprop(simple_model):
    cfg = OptimizerConfig(
        type="rmsprop",
        optimizers={
            "rmsprop": {"lr": 1e-3, "alpha": 0.99, "momentum": 0.0, "weight_decay": 0.0}
        },
    )
    opt = build_optimizer(simple_model, cfg)
    assert isinstance(opt, torch.optim.RMSprop)


def test_build_optimizer_unknown_type(simple_model):
    cfg = OptimizerConfig(
        type="unknown",
        optimizers={"unknown": {"lr": 1e-3}},
    )
    with pytest.raises(ValueError):
        build_optimizer(simple_model, cfg)


def test_build_optimizer_none_raises(simple_model):
    with pytest.raises((ValueError, AttributeError)):
        build_optimizer(simple_model, None)


def test_build_optimizer_lr_is_set(simple_model):
    cfg = OptimizerConfig(
        type="adam",
        optimizers={"adam": {"lr": 5e-4, "weight_decay": 0.0, "betas": [0.9, 0.999]}},
    )
    opt = build_optimizer(simple_model, cfg)
    assert opt.param_groups[0]["lr"] == pytest.approx(5e-4)


# ------------------------------------------------------------------ #
# build_metrics
# ------------------------------------------------------------------ #

def test_build_metrics_returns_dict_of_callables():
    cfg = MetricConfig(metrics=["dice_score", "iou_score", "recall"])
    metrics = build_metrics(cfg)
    assert set(metrics.keys()) == {"dice_score", "iou_score", "recall"}
    for fn in metrics.values():
        assert callable(fn)


def test_build_metrics_all_supported():
    cfg = MetricConfig(metrics=["dice_score", "iou_score", "recall", "precision", "specificity", "hd95"])
    metrics = build_metrics(cfg)
    assert len(metrics) == 6


def test_build_metrics_empty():
    cfg = MetricConfig(metrics=[])
    metrics = build_metrics(cfg)
    assert metrics == {}


def test_build_metrics_invalid_name():
    cfg = MetricConfig(metrics=["nonexistent_metric"])
    with pytest.raises(ValueError):
        build_metrics(cfg)


# ------------------------------------------------------------------ #
# build_scheduler
# ------------------------------------------------------------------ #

def test_build_scheduler_cosine(simple_model):
    opt = torch.optim.Adam(simple_model.parameters(), lr=1e-3)
    cfg = SchedulerConfig(
        type="cosine",
        schedulers={"cosine": {"min_lr": 1e-6}},
    )
    scheduler = build_scheduler(opt, cfg, epochs=10, steps_per_epoch=100)
    assert isinstance(scheduler, CosineAnnealingLR)


def test_build_scheduler_one_cycle(simple_model):
    opt = torch.optim.Adam(simple_model.parameters(), lr=1e-3)
    cfg = SchedulerConfig(
        type="one_cycle",
        schedulers={
            "one_cycle": {
                "max_lr": 1e-2,
                "pct_start": 0.3,
                "div_factor": 25,
                "final_div_factor": 1e4,
            }
        },
    )
    scheduler = build_scheduler(opt, cfg, epochs=5, steps_per_epoch=10)
    assert isinstance(scheduler, OneCycleLR)


def test_build_scheduler_none_type(simple_model):
    opt = torch.optim.Adam(simple_model.parameters(), lr=1e-3)
    cfg = SchedulerConfig(type="none", schedulers={})
    result = build_scheduler(opt, cfg, epochs=10, steps_per_epoch=100)
    assert result is None


def test_build_scheduler_unknown_type(simple_model):
    opt = torch.optim.Adam(simple_model.parameters(), lr=1e-3)
    cfg = SchedulerConfig(
        type="unknown_sched",
        schedulers={"unknown_sched": {}},
    )
    with pytest.raises(ValueError):
        build_scheduler(opt, cfg, epochs=10, steps_per_epoch=100)
