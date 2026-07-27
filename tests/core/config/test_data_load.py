import pytest
import yaml

from src.core.config import load_config, ConfigParseError, ConfigValidationError


def _write_yaml(path, data):
    with open(path, "w") as f:
        yaml.dump(data, f)


@pytest.fixture
def minimal_valid_config():
    return {
        "data_path": "/tmp/data",
        "raw_paths": {
            "raw_dir": "raw",
            "train_dir": "raw/train",
            "val_dir": "raw/val",
            "test_dir": "raw/test",
        },
        "processed_paths": {
            "raw_dir": "processed",
            "train_dir": "processed/train",
            "val_dir": "processed/val",
            "test_dir": "processed/test",
        },
        "sample_paths": {
            "raw_dir": "sample",
            "train_dir": "sample/train",
            "val_dir": "sample/val",
            "test_dir": "sample/test",
        },
        "dataset_percent": {"train": 1.0, "val": 1.0, "test": 1.0},
        "train_transform": [{"name": "ToTensor"}],
        "val_transform": [{"name": "ToTensor"}],
        "test_transform": [{"name": "ToTensor"}],
        "loader": {
            "train": {
                "batch_size": 2,
                "shuffle": True,
                "num_workers": 0,
                "pin_memory": False,
                "persistent_workers": False,
                "prefetch_factor": 2,
                "drop_last": False,
            },
            "val": {
                "batch_size": 1,
                "shuffle": False,
                "num_workers": 0,
                "pin_memory": False,
                "persistent_workers": False,
                "prefetch_factor": 2,
                "drop_last": False,
            },
            "test": {
                "batch_size": 1,
                "shuffle": False,
                "num_workers": 0,
                "pin_memory": False,
                "persistent_workers": False,
                "prefetch_factor": 2,
                "drop_last": False,
            },
        },
        "model": {
            "input_channels": 4,
            "output_classes": 4,
            "middle_channels": 512,
            "encoder_channels": [64, 128, 256],
            "decoder_channels": [256, 128, 64],
            "initializer": {"type": "he", "types": {"he": {}}},
            "normalization": {
                "type": "batch",
                "types": {"batch": {"eps": 1e-5, "momentum": 0.1}},
            },
            "dropout": {"rate": 0.0},
        },
        "activation": {
            "encoder": {"type": "relu", "types": {"relu": {"inplace": True}}},
            "decoder": {"type": "relu", "types": {"relu": {"inplace": True}}},
        },
        "loss": {
            "type": "combined",
            "types": {
                "dice": {"eps": 1e-6},
                "focal": {"gamma": 2.0},
                "combined": {"dice_weight": 0.5, "focal_weight": 0.5},
            },
        },
        "train_metrics": ["dice_score", "iou_score"],
        "val_metrics": ["dice_score", "hd95"],
        "optimizer": {
            "type": "adam",
            "optimizers": {
                "adam": {"lr": 0.0001, "weight_decay": 0.0, "betas": [0.9, 0.999]}
            },
        },
        "scheduler": {
            "type": "cosine",
            "schedulers": {"cosine": {"min_lr": 1e-6}},
        },
        "training": {
            "epochs": 10,
            "mixed_precision": False,
            "save_best_on": "dice_score",
            "early_stopping": False,
            "early_stopping_patience": 5,
            "device": "cpu",
        },
    }


def test_load_config_valid(tmp_path, minimal_valid_config):
    cfg_path = tmp_path / "config.yaml"
    _write_yaml(cfg_path, minimal_valid_config)

    cfg = load_config(cfg_path)

    assert cfg.model.input_channels == 4
    assert cfg.model.output_classes == 4
    assert cfg.training.epochs == 10
    assert cfg.training.device == "cpu"
    assert cfg.dataset_percent.train == 1.0
    assert cfg.loss.type == "combined"
    assert cfg.optimizer.type == "adam"
    assert cfg.data_path == "/tmp/data"


def test_load_config_paths_are_joined_with_data_path(tmp_path, minimal_valid_config):
    cfg_path = tmp_path / "config.yaml"
    _write_yaml(cfg_path, minimal_valid_config)

    cfg = load_config(cfg_path)

    assert cfg.raw_dirs.train_dir.startswith("/tmp/data")
    assert cfg.processed_dirs.test_dir.startswith("/tmp/data")
    assert cfg.sample_dirs.val_dir.startswith("/tmp/data")


def test_load_config_missing_file(tmp_path):
    with pytest.raises(ConfigParseError):
        load_config(tmp_path / "nonexistent.yaml")


def test_load_config_empty_file(tmp_path):
    cfg_path = tmp_path / "empty.yaml"
    cfg_path.write_text("")
    with pytest.raises(ConfigParseError):
        load_config(cfg_path)


def test_load_config_invalid_yaml(tmp_path):
    cfg_path = tmp_path / "bad.yaml"
    cfg_path.write_text("key: [\nbad yaml that is not closed")
    with pytest.raises(ConfigParseError):
        load_config(cfg_path)


def test_load_config_missing_model_key(tmp_path, minimal_valid_config):
    del minimal_valid_config["model"]
    cfg_path = tmp_path / "config.yaml"
    _write_yaml(cfg_path, minimal_valid_config)

    with pytest.raises(ConfigValidationError):
        load_config(cfg_path)


def test_load_config_missing_optimizer_key(tmp_path, minimal_valid_config):
    del minimal_valid_config["optimizer"]
    cfg_path = tmp_path / "config.yaml"
    _write_yaml(cfg_path, minimal_valid_config)

    with pytest.raises(ConfigValidationError):
        load_config(cfg_path)


def test_load_config_dataset_percent_out_of_range(tmp_path, minimal_valid_config):
    minimal_valid_config["dataset_percent"]["train"] = 1.5
    cfg_path = tmp_path / "config.yaml"
    _write_yaml(cfg_path, minimal_valid_config)

    with pytest.raises(ConfigValidationError):
        load_config(cfg_path)


def test_load_config_epochs_below_one(tmp_path, minimal_valid_config):
    minimal_valid_config["training"]["epochs"] = 0
    cfg_path = tmp_path / "config.yaml"
    _write_yaml(cfg_path, minimal_valid_config)

    with pytest.raises(ConfigValidationError):
        load_config(cfg_path)


def test_load_config_dropout_out_of_range(tmp_path, minimal_valid_config):
    minimal_valid_config["model"]["dropout"] = {"rate": 1.5}
    cfg_path = tmp_path / "config.yaml"
    _write_yaml(cfg_path, minimal_valid_config)

    with pytest.raises(ConfigValidationError):
        load_config(cfg_path)


def test_load_config_combined_loss_weights_dont_sum_to_one(tmp_path, minimal_valid_config):
    minimal_valid_config["loss"]["types"]["combined"] = {
        "dice_weight": 0.7,
        "focal_weight": 0.7,
    }
    cfg_path = tmp_path / "config.yaml"
    _write_yaml(cfg_path, minimal_valid_config)

    with pytest.raises(ConfigValidationError):
        load_config(cfg_path)


def test_load_config_batch_size_below_one(tmp_path, minimal_valid_config):
    minimal_valid_config["loader"]["train"]["batch_size"] = 0
    cfg_path = tmp_path / "config.yaml"
    _write_yaml(cfg_path, minimal_valid_config)

    with pytest.raises(ConfigValidationError):
        load_config(cfg_path)


def test_load_config_optimizer_type_not_in_optimizers(tmp_path, minimal_valid_config):
    minimal_valid_config["optimizer"]["type"] = "sgd"
    cfg_path = tmp_path / "config.yaml"
    _write_yaml(cfg_path, minimal_valid_config)

    with pytest.raises(ConfigValidationError):
        load_config(cfg_path)


def test_load_config_transform_missing_name(tmp_path, minimal_valid_config):
    minimal_valid_config["train_transform"] = [{"height": 128, "width": 128}]
    cfg_path = tmp_path / "config.yaml"
    _write_yaml(cfg_path, minimal_valid_config)

    with pytest.raises(ConfigValidationError):
        load_config(cfg_path)


def test_load_config_val_metrics_parsed(tmp_path, minimal_valid_config):
    cfg_path = tmp_path / "config.yaml"
    _write_yaml(cfg_path, minimal_valid_config)

    cfg = load_config(cfg_path)

    assert "dice_score" in cfg.val_metrics.metrics
    assert "hd95" in cfg.val_metrics.metrics


def test_load_config_scheduler_fields(tmp_path, minimal_valid_config):
    cfg_path = tmp_path / "config.yaml"
    _write_yaml(cfg_path, minimal_valid_config)

    cfg = load_config(cfg_path)

    assert cfg.scheduler.type == "cosine"
    assert "cosine" in cfg.scheduler.schedulers
