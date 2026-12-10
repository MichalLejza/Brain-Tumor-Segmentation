import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from segmentation.config import (
    ConfigContent,
    ConfigIssue,
    ConfigParseError,
    ConfigValidationError,
    load_config,
)


def issue_paths(error: ConfigValidationError) -> set[str]:
    return {issue.path for issue in error.issues}


def test_repository_config_is_valid(config_path: Path) -> None:
    """The config.yaml shipped with the repo must always load."""
    config: ConfigContent = load_config(config_path)

    assert isinstance(config, ConfigContent)
    assert config.model.input_channels == 4
    assert config.model.output_classes == 4
    assert config.model.encoder_channels == [64, 128, 256, 512]
    assert config.model.decoder_channels == [512, 256, 128, 64]
    assert config.activations.encoder["type"] == "silu"
    assert config.loss.type == "combined"
    assert config.optimizer.type == "adam"
    assert config.scheduler.type == "cosine"
    assert "hd95" in config.val_metrics.metrics
    assert config.train_loader.batch_size == 16


def test_paths_are_joined_with_data_path(raw_config: dict[str, Any], write_config: Callable[..., Path]) -> None:
    raw_config["data_path"] = "/data/root"
    config: ConfigContent = load_config(write_config(raw_config))

    assert config.data_path == "/data/root"
    assert config.processed_dirs.train_dir == os.path.join("/data/root", "processed/train")
    assert config.raw_dirs.test_dir == os.path.join("/data/root", "raw/test")
    assert config.sample_dirs.val_dir == os.path.join("/data/root", "samples/val")


def test_transforms_are_kept_in_order(raw_config: dict[str, Any], write_config: Callable[..., Path]) -> None:
    config: ConfigContent = load_config(write_config(raw_config))
    names: list[str] = [transform["name"] for transform in config.val_transforms.transforms]
    assert names == ["ToTensor", "Resize", "Normalize"]


def test_numeric_strings_are_coerced(raw_config: dict[str, Any], write_config: Callable[..., Path]) -> None:
    """YAML reads `1e-6` (without a dot) as a string; the loader must accept it."""
    raw_config["loss"]["types"]["dice"]["eps"] = "1e-6"
    raw_config["loader"]["train"]["batch_size"] = "8"
    config: ConfigContent = load_config(write_config(raw_config))

    assert config.train_loader.batch_size == 8


def test_missing_file_raises_parse_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigParseError, match="Cannot read"):
        load_config(tmp_path / "does_not_exist.yaml")


def test_empty_file_raises_parse_error(tmp_path: Path) -> None:
    path: Path = tmp_path / "empty.yaml"
    path.write_text("")
    with pytest.raises(ConfigParseError, match="empty"):
        load_config(path)


def test_invalid_yaml_raises_parse_error(tmp_path: Path) -> None:
    path: Path = tmp_path / "broken.yaml"
    path.write_text("model: [unclosed")
    with pytest.raises(ConfigParseError, match="Invalid YAML"):
        load_config(path)


def test_top_level_must_be_mapping(tmp_path: Path) -> None:
    path: Path = tmp_path / "list.yaml"
    path.write_text("- a\n- b\n")
    with pytest.raises(ConfigParseError, match="mapping"):
        load_config(path)


def test_missing_data_path_raises_parse_error(raw_config: dict[str, Any], write_config: Callable[..., Path]) -> None:
    del raw_config["data_path"]
    with pytest.raises(ConfigParseError, match="data_path"):
        load_config(write_config(raw_config))


def test_missing_top_level_sections_are_reported(raw_config: dict[str, Any], write_config: Callable[..., Path]) -> None:
    del raw_config["model"]
    del raw_config["optimizer"]
    with pytest.raises(ConfigValidationError) as error_info:
        load_config(write_config(raw_config))

    assert {"model", "optimizer"} <= issue_paths(error_info.value)


def test_all_issues_are_collected_at_once(raw_config: dict[str, Any], write_config: Callable[..., Path]) -> None:
    """The user should see every problem in one run, not one per attempt."""
    raw_config["loader"]["train"]["batch_size"] = 0
    raw_config["model"]["dropout"]["rate"] = 1.5
    raw_config["dataset_percent"]["val"] = 2.0
    raw_config["training"]["epochs"] = 0

    with pytest.raises(ConfigValidationError) as error_info:
        load_config(write_config(raw_config))

    assert {
        "loader.train.batch_size",
        "model.dropout.rate",
        "dataset_percent.val",
        "training.epochs",
    } <= issue_paths(error_info.value)


@pytest.mark.parametrize(
    "mutate, expected_path",
    [
        (lambda config_dict: config_dict["loader"]["val"].update(num_workers=0, persistent_workers=True),
         "loader.val.persistent_workers"),
        (lambda config_dict: config_dict["loss"]["types"]["combined"].update(dice_weight=0.7, focal_weight=0.7),
         "loss.types.combined"),
        (lambda config_dict: config_dict["optimizer"].update(type="adamw"), "optimizer.type"),
        (lambda config_dict: config_dict["scheduler"].update(type="step"), "scheduler.type"),
        (lambda config_dict: config_dict["model"].update(encoder_channels=[64, 0]), "model.encoder_channels[1]"),
        (lambda config_dict: config_dict["train_transform"][2].update(p=1.5), "train_transform[2].p"),
        (lambda config_dict: config_dict["train_metrics"].append(42), "train_metrics[5]"),
        (lambda config_dict: config_dict["training"].update(mixed_precision="yes"), "training.mixed_precision"),
        (lambda config_dict: config_dict["loader"]["train"].update(batch_size=True), "loader.train.batch_size"),
        (lambda config_dict: config_dict["activation"]["encoder"].pop("type"), "activation.encoder.type"),
    ],
    ids=[
        "persistent-workers-without-workers",
        "loss-weights-do-not-sum-to-one",
        "optimizer-not-defined",
        "scheduler-not-defined",
        "non-positive-channels",
        "probability-out-of-range",
        "non-string-metric",
        "non-bool-flag",
        "bool-is-not-int",
        "missing-activation-type",
    ],
)
def test_invalid_values_are_rejected(
    raw_config: dict[str, Any],
    write_config: Callable[..., Path],
    mutate: Callable[[dict[str, Any]], Any],
    expected_path: str,
) -> None:
    mutate(raw_config)
    with pytest.raises(ConfigValidationError) as error_info:
        load_config(write_config(raw_config))

    assert expected_path in issue_paths(error_info.value)


def test_validation_error_message_lists_issues() -> None:
    error: ConfigValidationError = ConfigValidationError(
        [ConfigIssue("a.b", "is required"), ConfigIssue("config_dict", "must be >= 1")]
    )
    assert str(error) == (
        "Configuration validation failed:\n"
        "  1. a.b: is required\n"
        "  2. config_dict: must be >= 1"
    )
