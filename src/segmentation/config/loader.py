import os
from pathlib import Path
from typing import Any

import yaml

from segmentation.config.errors import ConfigIssue, ConfigParseError, ConfigValidationError
from segmentation.config.schema import (
    ActivationConfig,
    ConfigContent,
    DataLoaderConfig,
    DataPercentConfig,
    LossConfig,
    MetricConfig,
    ModelConfig,
    OptimizerConfig,
    PathsConfig,
    SchedulerConfig,
    TrainingConfig,
    TransformsConfig,
)


def load_config(path: str | Path) -> ConfigContent:
    """
    Load config.yaml, validate types and ranges, and return the typed configuration.

    :param path: Path to the YAML file.
    :return: Fully validated :class:`ConfigContent`.
    :raises ConfigParseError: If the file cannot be read, is not valid YAML, is not a mapping,
                              or has no ``data_path``.
    :raises ConfigValidationError: With every problem found, if any value is missing or invalid.
    """
    config_file: Path = Path(path)
    try:
        raw_config: Any = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    except OSError as error:
        raise ConfigParseError(f"Cannot read config file: {config_file}") from error
    except yaml.YAMLError as error:
        raise ConfigParseError(f"Invalid YAML in config file: {config_file}") from error

    if raw_config is None:
        raise ConfigParseError(f"Config file is empty: {config_file}")
    if not isinstance(raw_config, dict):
        raise ConfigParseError(f"Top-level YAML must be a mapping/dict, got {type(raw_config).__name__}")

    data_path: Any = raw_config.get("data_path")
    if not isinstance(data_path, str) or not data_path.strip():
        raise ConfigParseError(f"data_path must be a non-empty string, got {type(data_path).__name__}")

    missing: list[ConfigIssue] = find_missing_sections(raw_config)
    if missing:
        raise ConfigValidationError(missing)
    return build_config(raw_config, data_path)


def find_missing_sections(raw_config: dict) -> list[ConfigIssue]:
    """Report every required top-level section that is absent."""
    required_sections: list[str] = [
        "data_path", "raw_paths", "processed_paths", "sample_paths", "dataset_percent",
        "train_transform", "val_transform", "test_transform", "loader", "model", "activation",
        "loss", "train_metrics", "val_metrics", "optimizer", "scheduler", "training",
    ]
    return [ConfigIssue(section, "is required") for section in required_sections if section not in raw_config]


def build_config(raw_config: dict, data_path: str) -> ConfigContent:
    """
    Parse every section into its dataclass, collecting all issues before failing.

    :param raw_config: Top-level mapping loaded from YAML (all sections present).
    :param data_path: Data root that relative directories are joined with.
    :raises ConfigValidationError: If any value is invalid.
    """
    issues: list[ConfigIssue] = []
    loader_section: dict = require_dict(raw_config["loader"], "loader", issues)
    optimizer: OptimizerConfig = parse_optimizer(raw_config["optimizer"], "optimizer", issues)
    scheduler: SchedulerConfig = parse_scheduler(raw_config["scheduler"], "scheduler", issues)
    check_selected_variants(optimizer, scheduler, issues)

    config: ConfigContent = ConfigContent(
        raw_dirs=parse_paths(raw_config["raw_paths"], "raw_paths", data_path, issues),
        processed_dirs=parse_paths(raw_config["processed_paths"], "processed_paths", data_path, issues),
        sample_dirs=parse_paths(raw_config["sample_paths"], "sample_paths", data_path, issues),
        dataset_percent=parse_dataset_percent(raw_config["dataset_percent"], "dataset_percent", issues),
        train_transforms=parse_transforms(raw_config["train_transform"], "train_transform", issues),
        val_transforms=parse_transforms(raw_config["val_transform"], "val_transform", issues),
        test_transforms=parse_transforms(raw_config["test_transform"], "test_transform", issues),
        train_loader=parse_loader(loader_section.get("train"), "loader.train", issues),
        val_loader=parse_loader(loader_section.get("val"), "loader.val", issues),
        test_loader=parse_loader(loader_section.get("test"), "loader.test", issues),
        model=parse_model(raw_config["model"], "model", issues),
        activations=parse_activation(raw_config["activation"], "activation", issues),
        loss=parse_loss(raw_config["loss"], "loss", issues),
        metrics=parse_metrics(raw_config["train_metrics"], "train_metrics", issues),
        val_metrics=parse_metrics(raw_config["val_metrics"], "val_metrics", issues),
        optimizer=optimizer,
        scheduler=scheduler,
        training=parse_training(raw_config["training"], "training", issues),
        data_path=data_path,
    )
    if issues:
        raise ConfigValidationError(issues)
    return config


def parse_paths(value: Any, path: str, data_path: str, issues: list[ConfigIssue]) -> PathsConfig:
    """Parse a raw/processed/sample paths block, joining each directory with `data_path`."""
    section: dict = require_dict(value, path, issues)
    directories: dict[str, str] = {
        key: os.path.join(data_path, require_nonempty_str(section.get(key), f"{path}.{key}", issues) or "")
        for key in ("raw_dir", "train_dir", "val_dir", "test_dir")
    }
    return PathsConfig(**directories)


def parse_dataset_percent(value: Any, path: str, issues: list[ConfigIssue]) -> DataPercentConfig:
    """Parse the fraction of each split to load; every value must be in [0, 1]."""
    section: dict = require_dict(value, path, issues)
    fractions: dict[str, float] = {}
    for split in ("train", "val", "test"):
        fraction: float | None = require_fraction(section.get(split), f"{path}.{split}", issues)
        fractions[split] = fraction or 0.0
    return DataPercentConfig(**fractions)


def parse_transforms(value: Any, path: str, issues: list[ConfigIssue]) -> TransformsConfig:
    """Parse a transform list; each item needs a ``name`` and an optional ``p`` in [0, 1]."""
    transforms: list[dict] = []
    for index, item in enumerate(require_list(value, path, issues)):
        item_path: str = f"{path}[{index}]"
        transform: dict = require_dict(item, item_path, issues)
        require_nonempty_str(transform.get("name"), f"{item_path}.name", issues)
        if "p" in transform:
            require_fraction(transform["p"], f"{item_path}.p", issues)
        transforms.append(dict(transform))
    return TransformsConfig(transforms=transforms)


def parse_loader(value: Any, path: str, issues: list[ConfigIssue]) -> DataLoaderConfig:
    """Parse the DataLoader settings of one split."""
    section: dict = require_dict(value, path, issues)
    batch_size: int | None = require_int(section.get("batch_size"), f"{path}.batch_size", issues, minimum=1)
    worker_count: int | None = require_int(section.get("num_workers"), f"{path}.num_workers", issues, minimum=0)
    prefetch_factor: int | None = require_int(section.get("prefetch_factor"), f"{path}.prefetch_factor",
                                              issues, minimum=0)
    persistent_workers: bool | None = require_bool(section.get("persistent_workers"),
                                                   f"{path}.persistent_workers", issues)
    if worker_count == 0 and persistent_workers is True:
        issues.append(ConfigIssue(f"{path}.persistent_workers", "cannot be true when num_workers == 0"))

    return DataLoaderConfig(
        batch_size=batch_size or 1,
        shuffle=bool(require_bool(section.get("shuffle"), f"{path}.shuffle", issues)),
        num_workers=worker_count or 0,
        pin_memory=bool(require_bool(section.get("pin_memory"), f"{path}.pin_memory", issues)),
        persistent_workers=bool(persistent_workers),
        prefetch_factor=prefetch_factor or 0,
        drop_last=bool(require_bool(section.get("drop_last"), f"{path}.drop_last", issues)),
    )


def parse_model(value: Any, path: str, issues: list[ConfigIssue]) -> ModelConfig:
    """Parse the U-Net architecture section."""
    section: dict = require_dict(value, path, issues)
    initializer: dict = require_typed_section(section.get("initializer"), f"{path}.initializer", issues)
    normalization: dict = require_typed_section(section.get("normalization"), f"{path}.normalization", issues)
    dropout: dict = require_dict(section.get("dropout"), f"{path}.dropout", issues)
    require_fraction(dropout.get("rate"), f"{path}.dropout.rate", issues)

    return ModelConfig(
        input_channels=require_int(section.get("input_channels"), f"{path}.input_channels", issues) or 0,
        output_classes=require_int(section.get("output_classes"), f"{path}.output_classes", issues) or 0,
        encoder_channels=require_channel_list(section.get("encoder_channels"), f"{path}.encoder_channels", issues),
        middle_channels=require_int(section.get("middle_channels"), f"{path}.middle_channels", issues) or 0,
        decoder_channels=require_channel_list(section.get("decoder_channels"), f"{path}.decoder_channels", issues),
        initializer=dict(initializer),
        normalization=dict(normalization),
        dropout=dict(dropout),
    )


def parse_activation(value: Any, path: str, issues: list[ConfigIssue]) -> ActivationConfig:
    """Parse the encoder and decoder activation sections."""
    section: dict = require_dict(value, path, issues)
    encoder: dict = require_typed_section(section.get("encoder"), f"{path}.encoder", issues)
    decoder: dict = require_typed_section(section.get("decoder"), f"{path}.decoder", issues)
    return ActivationConfig(encoder=dict(encoder), decoder=dict(decoder))


def parse_loss(value: Any, path: str, issues: list[ConfigIssue]) -> LossConfig:
    """Parse the loss section; combined-loss weights must each be in [0, 1] and sum to 1."""
    section: dict = require_typed_section(value, path, issues)
    variants: dict = section.get("types") if isinstance(section.get("types"), dict) else {}

    dice_params: Any = variants.get("dice")
    if isinstance(dice_params, dict) and "eps" in dice_params:
        require_float(dice_params["eps"], f"{path}.types.dice.eps", issues)
    focal_params: Any = variants.get("focal")
    if isinstance(focal_params, dict) and "gamma" in focal_params:
        require_float(focal_params["gamma"], f"{path}.types.focal.gamma", issues)

    combined_params: Any = variants.get("combined")
    if isinstance(combined_params, dict):
        dice_weight: float | None = require_fraction(combined_params.get("dice_weight"),
                                                     f"{path}.types.combined.dice_weight", issues)
        focal_weight: float | None = require_fraction(combined_params.get("focal_weight"),
                                                      f"{path}.types.combined.focal_weight", issues)
        if dice_weight is not None and focal_weight is not None and abs(dice_weight + focal_weight - 1.0) > 1e-6:
            weight_sum: float = dice_weight + focal_weight
            issues.append(ConfigIssue(f"{path}.types.combined",
                                      f"dice_weight + focal_weight should sum to 1.0, got {weight_sum}"))
    return LossConfig(type=str(section.get("type")), types=dict(variants))


def parse_metrics(value: Any, path: str, issues: list[ConfigIssue]) -> MetricConfig:
    """Parse a list of metric names."""
    metric_names: list[str] = []
    for index, item in enumerate(require_list(value, path, issues)):
        if isinstance(item, str):
            metric_names.append(item)
        else:
            issues.append(ConfigIssue(f"{path}[{index}]", f"must be a string, got {type(item).__name__}"))
    return MetricConfig(metrics=metric_names)


def parse_optimizer(value: Any, path: str, issues: list[ConfigIssue]) -> OptimizerConfig:
    """Parse the optimizer section (selected ``type`` plus parameters of every variant)."""
    section: dict = require_dict(value, path, issues)
    require_nonempty_str(section.get("type"), f"{path}.type", issues)
    variants: dict = require_dict(section.get("optimizers"), f"{path}.optimizers", issues)
    for optimizer_name, params in variants.items():
        if isinstance(params, dict) and "lr" in params:
            require_float(params["lr"], f"{path}.optimizers.{optimizer_name}.lr", issues)
    return OptimizerConfig(type=str(section.get("type")), optimizers=dict(variants))


def parse_scheduler(value: Any, path: str, issues: list[ConfigIssue]) -> SchedulerConfig:
    """Parse the scheduler section (selected ``type`` plus parameters of every variant)."""
    section: dict = require_dict(value, path, issues)
    require_nonempty_str(section.get("type"), f"{path}.type", issues)
    variants: dict = require_dict(section.get("schedulers"), f"{path}.schedulers", issues)

    schedulers: dict[str, dict] = {}
    for scheduler_name, params in variants.items():
        if not isinstance(params, dict):
            issues.append(ConfigIssue(f"{path}.schedulers.{scheduler_name}",
                                      f"must be a mapping/dict, got {type(params).__name__}"))
            continue
        for key in ("min_lr", "max_lr", "pct_start", "div_factor", "final_div_factor"):
            if key in params:
                require_float(params[key], f"{path}.schedulers.{scheduler_name}.{key}", issues)
        schedulers[str(scheduler_name)] = dict(params)
    return SchedulerConfig(type=str(section.get("type")), schedulers=schedulers)


def parse_training(value: Any, path: str, issues: list[ConfigIssue]) -> TrainingConfig:
    """Parse the training-loop section."""
    section: dict = require_dict(value, path, issues)
    return TrainingConfig(
        epochs=require_int(section.get("epochs"), f"{path}.epochs", issues, minimum=1) or 1,
        mixed_precision=bool(require_bool(section.get("mixed_precision"), f"{path}.mixed_precision", issues)),
        save_best_on=require_nonempty_str(section.get("save_best_on"), f"{path}.save_best_on", issues) or "",
        early_stopping=bool(require_bool(section.get("early_stopping"), f"{path}.early_stopping", issues)),
        early_stopping_patience=require_int(section.get("early_stopping_patience"),
                                            f"{path}.early_stopping_patience", issues, minimum=0) or 0,
        device=require_nonempty_str(section.get("device"), f"{path}.device", issues) or "",
    )


def check_selected_variants(optimizer: OptimizerConfig, scheduler: SchedulerConfig,
                            issues: list[ConfigIssue]) -> None:
    """The selected optimizer and scheduler ``type`` must have a parameter block."""
    if optimizer.type and optimizer.type not in optimizer.optimizers:
        issues.append(ConfigIssue("optimizer.type", f"'{optimizer.type}' not present in optimizer.optimizers"))
    if scheduler.type and scheduler.type not in scheduler.schedulers:
        issues.append(ConfigIssue("scheduler.type", f"'{scheduler.type}' not present in scheduler.schedulers"))


def require_dict(value: Any, path: str, issues: list[ConfigIssue]) -> dict:
    if isinstance(value, dict):
        return value
    issues.append(ConfigIssue(path, f"must be a mapping/dict, got {type(value).__name__}"))
    return {}


def require_list(value: Any, path: str, issues: list[ConfigIssue]) -> list:
    if isinstance(value, list):
        return value
    issues.append(ConfigIssue(path, f"must be a list, got {type(value).__name__}"))
    return []


def require_typed_section(value: Any, path: str, issues: list[ConfigIssue]) -> dict:
    """A section with a selected ``type`` string and a ``types`` mapping of variant parameters."""
    section: dict = require_dict(value, path, issues)
    if section or isinstance(value, dict):
        require_nonempty_str(section.get("type"), f"{path}.type", issues)
        require_dict(section.get("types"), f"{path}.types", issues)
    return section


def require_nonempty_str(value: Any, path: str, issues: list[ConfigIssue]) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    issues.append(ConfigIssue(path, f"must be a non-empty string, got {type(value).__name__}"))
    return None


def require_bool(value: Any, path: str, issues: list[ConfigIssue]) -> bool | None:
    if isinstance(value, bool):
        return value
    issues.append(ConfigIssue(path, f"must be a boolean, got {type(value).__name__}"))
    return None


def require_int(value: Any, path: str, issues: list[ConfigIssue], minimum: int | None = None) -> int | None:
    """Accept an int or an integer string; bools are rejected even though bool subclasses int."""
    number: int | None = None
    if isinstance(value, int) and not isinstance(value, bool):
        number = value
    elif isinstance(value, str) and value.strip().lstrip("-").isdigit():
        number = int(value.strip())

    if number is None:
        found: str = "bool" if isinstance(value, bool) else type(value).__name__
        issues.append(ConfigIssue(path, f"must be an int, got {found}"))
    elif minimum is not None and number < minimum:
        issues.append(ConfigIssue(path, f"must be >= {minimum}, got {number}"))
    return number


def require_float(value: Any, path: str, issues: list[ConfigIssue]) -> float | None:
    """Accept a number or a numeric string (YAML reads ``1e-6`` without a dot as a string)."""
    if isinstance(value, bool):
        issues.append(ConfigIssue(path, "must be a number, got bool"))
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            issues.append(ConfigIssue(path, f"must be a number, got {value!r}"))
            return None
    issues.append(ConfigIssue(path, f"must be a number (int/float), got {type(value).__name__}"))
    return None


def require_fraction(value: Any, path: str, issues: list[ConfigIssue]) -> float | None:
    """A number in [0, 1], e.g. a probability or a dataset fraction."""
    number: float | None = require_float(value, path, issues)
    if number is not None and not 0.0 <= number <= 1.0:
        issues.append(ConfigIssue(path, f"must be in [0, 1], got {number}"))
    return number


def require_channel_list(value: Any, path: str, issues: list[ConfigIssue]) -> list[int]:
    """A list of positive channel widths."""
    widths: list[int] = []
    for index, item in enumerate(require_list(value, path, issues)):
        width: int | None = require_int(item, f"{path}[{index}]", issues, minimum=1)
        if width is not None:
            widths.append(width)
    return widths
