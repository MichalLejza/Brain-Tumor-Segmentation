import os.path
from pathlib import Path
from .errors import ConfigIssue, ConfigParseError, ConfigValidationError
from .dataclasses import (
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
    Load config.yaml, validate basic types/ranges, and return ConfigContent.

    Raises:
      - ConfigParseError: when file cannot be read / YAML is invalid
      - ConfigValidationError: when values are missing/invalid
    """
    p = Path(path)

    try:
        import yaml
    except Exception as e:
        raise ConfigParseError("PyYAML is required. Install with: pip install pyyaml") from e

    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except OSError as e:
        raise ConfigParseError(f"Cannot read config file: {p}") from e
    except Exception as e:
        raise ConfigParseError(f"Invalid YAML in config file: {p}") from e

    if raw is None:
        raise ConfigParseError(f"Config file is empty: {p}")
    if not isinstance(raw, dict):
        raise ConfigParseError(f"Top-level YAML must be a mapping/dict, got {type(raw).__name__}")

    data_path = _require_nonempty_str(raw.get("data_path"), "data_path", None, hard_fail=True)
    cfg = _build_config(raw, data_path)
    setattr(cfg, "data_path", data_path)


    # dataclasses.py doesn't include data_path in ConfigContent -> keep as dynamic attribute

    return cfg


def _build_config(d: dict, data_path: str) -> ConfigContent:
    """
    Validate and assemble a :class:`ConfigContent` from the raw YAML dict.

    :param d: Top-level mapping loaded from YAML.
    :param data_path: Absolute data root path used to resolve relative directory entries.
    :raises ConfigValidationError: If any required keys are missing or values are invalid.
    :return: Fully populated :class:`ConfigContent`.
    """
    issues: list[ConfigIssue] = []

    required_top = [
        "data_path",
        "raw_paths",
        "processed_paths",
        "sample_paths",
        "dataset_percent",
        "train_transform",
        "val_transform",
        "test_transform",
        "loader",
        "model",
        "activation",
        "loss",
        "train_metrics",
        "val_metrics",
        "optimizer",
        "scheduler",
        "training",
    ]
    for k in required_top:
        if k not in d:
            issues.append(ConfigIssue(k, "is required"))

    if issues:
        raise ConfigValidationError(issues)

    raw_dirs = _parse_paths_block(d.get("raw_paths"), "raw_paths", data_path, issues)
    processed_dirs = _parse_paths_block(d.get("processed_paths"), "processed_paths", data_path, issues)
    sample_dirs = _parse_paths_block(d.get("sample_paths"), "sample_paths", data_path, issues)

    dataset_percent = _parse_dataset_percent(d.get("dataset_percent"), "dataset_percent", issues)

    train_transforms = _parse_transforms(d.get("train_transform"), "train_transform", issues)
    val_transforms = _parse_transforms(d.get("val_transform"), "val_transform", issues)
    test_transforms = _parse_transforms(d.get("test_transform"), "test_transform", issues)

    loader_block = _require_dict(d.get("loader"), "loader", issues)
    train_loader = _parse_loader_split(loader_block.get("train"), "loader.train", issues)
    val_loader = _parse_loader_split(loader_block.get("val"), "loader.val", issues)
    test_loader = _parse_loader_split(loader_block.get("test"), "loader.test", issues)

    model = _parse_model(d.get("model"), "model", issues)
    activations = _parse_activation(d.get("activation"), "activation", issues)
    loss = _parse_loss(d.get("loss"), "loss", issues)

    metrics = _parse_metrics(d.get("train_metrics"), "train_metrics", issues)
    val_metrics = _parse_metrics(d.get("val_metrics"), "val_metrics", issues)

    optimizer = _parse_optimizer(d.get("optimizer"), "optimizer", issues)
    scheduler = _parse_scheduler(d.get("scheduler"), "scheduler", issues)
    training = _parse_training(d.get("training"), "training", issues)

    _cross_checks(optimizer=optimizer, scheduler=scheduler, issues=issues)

    if issues:
        raise ConfigValidationError(issues)

    return ConfigContent(
        raw_dirs=raw_dirs,
        processed_dirs=processed_dirs,
        sample_dirs=sample_dirs,
        dataset_percent=dataset_percent,
        train_transforms=train_transforms,
        val_transforms=val_transforms,
        test_transforms=test_transforms,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        model=model,
        activations=activations,
        loss=loss,
        metrics=metrics,
        val_metrics=val_metrics,
        optimizer=optimizer,
        scheduler=scheduler,
        training=training,
    )


# -----------------------------
# Parsers
# -----------------------------

def _parse_paths_block(value, path: str, data_path: str, issues: list[ConfigIssue]) -> PathsConfig:
    """
    Parse a paths block (raw_paths / processed_paths / sample_paths) into a :class:`PathsConfig`.

    :param value: Raw value of the block from the YAML dict.
    :param path: Config key path used in issue messages.
    :param data_path: Data root prepended to each relative directory string.
    :param issues: Accumulator list for validation issues.
    :return: :class:`PathsConfig` with resolved directory paths.
    """
    m = _require_dict(value, path, issues)

    raw_dir = _require_nonempty_str(m.get("raw_dir"), f"{path}.raw_dir", issues)
    train_dir = _require_nonempty_str(m.get("train_dir"), f"{path}.train_dir", issues)
    val_dir = _require_nonempty_str(m.get("val_dir"), f"{path}.val_dir", issues)
    test_dir = _require_nonempty_str(m.get("test_dir"), f"{path}.test_dir", issues)

    return PathsConfig(raw_dir=os.path.join(data_path, raw_dir) or "",
                       train_dir=os.path.join(data_path, train_dir) or "",
                       val_dir=os.path.join(data_path, val_dir) or "",
                       test_dir=os.path.join(data_path, test_dir) or "",
                       )


def _parse_dataset_percent(value, path: str, issues: list[ConfigIssue]) -> DataPercentConfig:
    """
    Parse the ``dataset_percent`` block into a :class:`DataPercentConfig`.

    Each fraction must be a float in ``[0, 1]``.

    :param value: Raw value of the block.
    :param path: Config key path used in issue messages.
    :param issues: Accumulator list for validation issues.
    :return: :class:`DataPercentConfig` with train/val/test fractions.
    """
    m = _require_dict(value, path, issues)

    train = _require_float(m.get("train"), f"{path}.train", issues)
    val = _require_float(m.get("val"), f"{path}.val", issues)
    test = _require_float(m.get("test"), f"{path}.test", issues)

    for name, v in [("train", train), ("val", val), ("test", test)]:
        if v is not None and not (0.0 <= v <= 1.0):
            issues.append(ConfigIssue(f"{path}.{name}", f"must be in [0, 1], got {v}"))

    return DataPercentConfig(train=train or 0.0, val=val or 0.0, test=test or 0.0)


def _parse_transforms(value, path: str, issues: list[ConfigIssue]) -> TransformsConfig:
    """
    Parse a transform sequence (list of dicts each with a ``name`` key) into a :class:`TransformsConfig`.

    :param value: Raw value of the transform list.
    :param path: Config key path used in issue messages.
    :param issues: Accumulator list for validation issues.
    :return: :class:`TransformsConfig` wrapping the validated transform list.
    """
    seq = _require_list(value, path, issues)

    transforms: list[dict] = []
    for i, item in enumerate(seq):
        ipath = f"{path}[{i}]"
        m = _require_dict(item, ipath, issues)

        name = m.get("name")
        if not isinstance(name, str) or not name.strip():
            issues.append(ConfigIssue(f"{ipath}.name", "must be a non-empty string"))

        transforms.append(dict(m))

        if "p" in m:
            p = _require_float(m.get("p"), f"{ipath}.p", issues)
            if p is not None and not (0.0 <= p <= 1.0):
                issues.append(ConfigIssue(f"{ipath}.p", f"must be in [0, 1], got {p}"))

    return TransformsConfig(transforms=transforms)


def _parse_loader_split(value, path: str, issues: list[ConfigIssue]) -> DataLoaderConfig:
    """
    Parse one DataLoader split block into a :class:`DataLoaderConfig`.

    :param value: Raw value of the loader split block.
    :param path: Config key path used in issue messages (e.g. ``"loader.train"``).
    :param issues: Accumulator list for validation issues.
    :return: :class:`DataLoaderConfig` for the split.
    """
    m = _require_dict(value, path, issues)

    batch_size = _require_int(m.get("batch_size"), f"{path}.batch_size", issues)
    shuffle = _require_bool(m.get("shuffle"), f"{path}.shuffle", issues)
    num_workers = _require_int(m.get("num_workers"), f"{path}.num_workers", issues)
    pin_memory = _require_bool(m.get("pin_memory"), f"{path}.pin_memory", issues)
    persistent_workers = _require_bool(m.get("persistent_workers"), f"{path}.persistent_workers", issues)
    prefetch_factor = _require_int(m.get("prefetch_factor"), f"{path}.prefetch_factor", issues)
    drop_last = _require_bool(m.get("drop_last"), f"{path}.drop_last", issues)

    if batch_size is not None and batch_size < 1:
        issues.append(ConfigIssue(f"{path}.batch_size", f"must be >= 1, got {batch_size}"))
    if num_workers is not None and num_workers < 0:
        issues.append(ConfigIssue(f"{path}.num_workers", f"must be >= 0, got {num_workers}"))
    if prefetch_factor is not None and prefetch_factor < 0:
        issues.append(ConfigIssue(f"{path}.prefetch_factor", f"must be >= 0, got {prefetch_factor}"))

    if isinstance(num_workers, int) and num_workers == 0 and persistent_workers is True:
        issues.append(ConfigIssue(f"{path}.persistent_workers", "cannot be true when num_workers == 0"))

    return DataLoaderConfig(
        batch_size=batch_size or 1,
        shuffle=bool(shuffle),
        num_workers=num_workers or 0,
        pin_memory=bool(pin_memory),
        persistent_workers=bool(persistent_workers),
        prefetch_factor=prefetch_factor or 0,
        drop_last=bool(drop_last),
    )


def _parse_model(value, path: str, issues: list[ConfigIssue]) -> ModelConfig:
    """
    Parse the ``model`` block into a :class:`ModelConfig`.

    :param value: Raw value of the model block.
    :param path: Config key path used in issue messages.
    :param issues: Accumulator list for validation issues.
    :return: :class:`ModelConfig` with architecture parameters.
    """
    m = _require_dict(value, path, issues)

    input_channels = _require_int(m.get("input_channels"), f"{path}.input_channels", issues)
    output_classes = _require_int(m.get("output_classes"), f"{path}.output_classes", issues)
    middle_channels = _require_int(m.get("middle_channels"), f"{path}.middle_channels", issues)

    encoder_channels = _require_list_int(m.get("encoder_channels"), f"{path}.encoder_channels", issues)
    decoder_channels = _require_list_int(m.get("decoder_channels"), f"{path}.decoder_channels", issues)

    initializer = _require_dict(m.get("initializer"), f"{path}.initializer", issues)
    normalization = _require_dict(m.get("normalization"), f"{path}.normalization", issues)
    dropout = _require_dict(m.get("dropout"), f"{path}.dropout", issues)

    _require_nonempty_str(initializer.get("type"), f"{path}.initializer.type", issues)
    _require_dict(initializer.get("types"), f"{path}.initializer.types", issues)

    _require_nonempty_str(normalization.get("type"), f"{path}.normalization.type", issues)
    _require_dict(normalization.get("types"), f"{path}.normalization.types", issues)

    rate = _require_float(dropout.get("rate"), f"{path}.dropout.rate", issues)
    if rate is not None and not (0.0 <= rate <= 1.0):
        issues.append(ConfigIssue(f"{path}.dropout.rate", f"must be in [0, 1], got {rate}"))

    return ModelConfig(
        input_channels=input_channels or 0,
        output_classes=output_classes or 0,
        encoder_channels=encoder_channels,
        middle_channels=middle_channels or 0,
        decoder_channels=decoder_channels,
        initializer=dict(initializer),
        normalization=dict(normalization),
        dropout=dict(dropout),
    )


def _parse_activation(value, path: str, issues: list[ConfigIssue]) -> ActivationConfig:
    """
    Parse the ``activation`` block into an :class:`ActivationConfig`.

    :param value: Raw value of the activation block.
    :param path: Config key path used in issue messages.
    :param issues: Accumulator list for validation issues.
    :return: :class:`ActivationConfig` with encoder and decoder activation dicts.
    """
    m = _require_dict(value, path, issues)

    enc = _require_dict(m.get("encoder"), f"{path}.encoder", issues)
    dec = _require_dict(m.get("decoder"), f"{path}.decoder", issues)

    _require_nonempty_str(enc.get("type"), f"{path}.encoder.type", issues)
    _require_dict(enc.get("types"), f"{path}.encoder.types", issues)

    _require_nonempty_str(dec.get("type"), f"{path}.decoder.type", issues)
    _require_dict(dec.get("types"), f"{path}.decoder.types", issues)

    return ActivationConfig(encoder=dict(enc), decoder=dict(dec))


def _parse_loss(value, path: str, issues: list[ConfigIssue]) -> LossConfig:
    """
    Parse the ``loss`` block into a :class:`LossConfig`.

    Validates type-specific parameters (eps for Dice, gamma for Focal,
    dice_weight + focal_weight summing to 1.0 for Combined).

    :param value: Raw value of the loss block.
    :param path: Config key path used in issue messages.
    :param issues: Accumulator list for validation issues.
    :return: :class:`LossConfig` with type and types dict.
    """
    m = _require_dict(value, path, issues)

    _require_nonempty_str(m.get("type"), f"{path}.type", issues)
    types = _require_dict(m.get("types"), f"{path}.types", issues)

    dice = types.get("dice")
    if isinstance(dice, dict) and "eps" in dice:
        _require_float(dice.get("eps"), f"{path}.types.dice.eps", issues)

    focal = types.get("focal")
    if isinstance(focal, dict) and "gamma" in focal:
        _require_float(focal.get("gamma"), f"{path}.types.focal.gamma", issues)

    combined = types.get("combined")
    if isinstance(combined, dict):
        dw = _require_float(combined.get("dice_weight"), f"{path}.types.combined.dice_weight", issues)
        fw = _require_float(combined.get("focal_weight"), f"{path}.types.combined.focal_weight", issues)
        if dw is not None and not (0.0 <= dw <= 1.0):
            issues.append(ConfigIssue(f"{path}.types.combined.dice_weight", f"must be in [0, 1], got {dw}"))
        if fw is not None and not (0.0 <= fw <= 1.0):
            issues.append(ConfigIssue(f"{path}.types.combined.focal_weight", f"must be in [0, 1], got {fw}"))
        if dw is not None and fw is not None:
            s = float(dw) + float(fw)
            if abs(s - 1.0) > 1e-6:
                issues.append(ConfigIssue(f"{path}.types.combined", f"dice_weight + focal_weight should sum to 1.0, got {s}"))

    return LossConfig(type=str(m.get("type")), types=dict(types))


def _parse_metrics(value, path: str, issues: list[ConfigIssue]) -> MetricConfig:
    """
    Parse a list of metric name strings into a :class:`MetricConfig`.

    :param value: Raw value expected to be a list of strings.
    :param path: Config key path used in issue messages.
    :param issues: Accumulator list for validation issues.
    :return: :class:`MetricConfig` with the validated metric name list.
    """
    seq = _require_list(value, path, issues)

    metrics: list[str] = []
    for i, v in enumerate(seq):
        if not isinstance(v, str):
            issues.append(ConfigIssue(f"{path}[{i}]", f"must be a string, got {type(v).__name__}"))
        else:
            metrics.append(v)
    return MetricConfig(metrics=metrics)


def _parse_optimizer(value, path: str, issues: list[ConfigIssue]) -> OptimizerConfig:
    """
    Parse the ``optimizer`` block into an :class:`OptimizerConfig`.

    :param value: Raw value of the optimizer block.
    :param path: Config key path used in issue messages.
    :param issues: Accumulator list for validation issues.
    :return: :class:`OptimizerConfig` with type and optimizers dict.
    """
    m = _require_dict(value, path, issues)

    _require_nonempty_str(m.get("type"), f"{path}.type", issues)
    optimizers = _require_dict(m.get("optimizers"), f"{path}.optimizers", issues)

    for opt_name, block in optimizers.items():
        if isinstance(block, dict) and "lr" in block:
            _require_float(block.get("lr"), f"{path}.optimizers.{opt_name}.lr", issues)

    return OptimizerConfig(type=str(m.get("type")), optimizers=dict(optimizers))


def _parse_scheduler(value, path: str, issues: list[ConfigIssue]) -> SchedulerConfig:
    """
    Parse the ``scheduler`` block into a :class:`SchedulerConfig`.

    :param value: Raw value of the scheduler block.
    :param path: Config key path used in issue messages.
    :param issues: Accumulator list for validation issues.
    :return: :class:`SchedulerConfig` with type and schedulers dict.
    """
    m = _require_dict(value, path, issues)

    _require_nonempty_str(m.get("type"), f"{path}.type", issues)
    schedulers = _require_dict(m.get("schedulers"), f"{path}.schedulers", issues)

    cosine = schedulers.get("cosine")
    if isinstance(cosine, dict) and "min_lr" in cosine:
        _require_float(cosine.get("min_lr"), f"{path}.schedulers.cosine.min_lr", issues)

    one_cycle = schedulers.get("one_cycle")
    if isinstance(one_cycle, dict):
        for k in ["max_lr", "pct_start", "div_factor", "final_div_factor"]:
            if k in one_cycle:
                _require_float(one_cycle.get(k), f"{path}.schedulers.one_cycle.{k}", issues)

    sched_dict: dict[str, dict] = {}
    for k, v in schedulers.items():
        if isinstance(v, dict):
            sched_dict[str(k)] = dict(v)
        else:
            issues.append(ConfigIssue(f"{path}.schedulers.{k}", f"must be a mapping/dict, got {type(v).__name__}"))

    return SchedulerConfig(type=str(m.get("type")), schedulers=sched_dict)


def _parse_training(value, path: str, issues: list[ConfigIssue]) -> TrainingConfig:
    """
    Parse the ``training`` block into a :class:`TrainingConfig`.

    :param value: Raw value of the training block.
    :param path: Config key path used in issue messages.
    :param issues: Accumulator list for validation issues.
    :return: :class:`TrainingConfig` with training hyper-parameters.
    """
    m = _require_dict(value, path, issues)

    epochs = _require_int(m.get("epochs"), f"{path}.epochs", issues)
    mixed_precision = _require_bool(m.get("mixed_precision"), f"{path}.mixed_precision", issues)
    save_best_on = _require_nonempty_str(m.get("save_best_on"), f"{path}.save_best_on", issues)
    early_stopping = _require_bool(m.get("early_stopping"), f"{path}.early_stopping", issues)
    patience = _require_int(m.get("early_stopping_patience"), f"{path}.early_stopping_patience", issues)
    device = _require_nonempty_str(m.get("device"), f"{path}.device", issues)

    if isinstance(epochs, int) and epochs < 1:
        issues.append(ConfigIssue(f"{path}.epochs", f"must be >= 1, got {epochs}"))
    if isinstance(patience, int) and patience < 0:
        issues.append(ConfigIssue(f"{path}.early_stopping_patience", f"must be >= 0, got {patience}"))

    return TrainingConfig(
        epochs=epochs or 1,
        mixed_precision=bool(mixed_precision),
        save_best_on=save_best_on or "",
        early_stopping=bool(early_stopping),
        early_stopping_patience=patience or 0,
        device=device or "",
    )


def _cross_checks(*, optimizer: OptimizerConfig, scheduler: SchedulerConfig, issues: list[ConfigIssue]) -> None:
    """
    Perform cross-field validation: ensure the active optimizer/scheduler type exists in its ``types`` dict.

    :param optimizer: Parsed :class:`OptimizerConfig`.
    :param scheduler: Parsed :class:`SchedulerConfig`.
    :param issues: Accumulator list for validation issues.
    """
    if isinstance(optimizer.type, str) and optimizer.type:
        if isinstance(optimizer.optimizers, dict) and optimizer.type not in optimizer.optimizers:
            issues.append(ConfigIssue("optimizer.type", f"'{optimizer.type}' not present in optimizer.optimizers"))

    if isinstance(scheduler.type, str) and scheduler.type:
        if isinstance(scheduler.schedulers, dict) and scheduler.type not in scheduler.schedulers:
            issues.append(ConfigIssue("scheduler.type", f"'{scheduler.type}' not present in scheduler.schedulers"))


# -----------------------------
# Low-level validators
# -----------------------------

def _require_dict(value, path: str, issues: list[ConfigIssue]) -> dict:
    """Return ``value`` if it is a dict, otherwise record an issue and return ``{}``."""
    if not isinstance(value, dict):
        issues.append(ConfigIssue(path, f"must be a mapping/dict, got {type(value).__name__}"))
        return {}
    return value


def _require_list(value, path: str, issues: list[ConfigIssue]) -> list:
    """Return ``value`` if it is a list, otherwise record an issue and return ``[]``."""
    if not isinstance(value, list):
        issues.append(ConfigIssue(path, f"must be a list, got {type(value).__name__}"))
        return []
    return value


def _require_nonempty_str(value, path: str, issues: list[ConfigIssue] | None, hard_fail: bool = False) -> str | None:
    """
    Return ``value`` if it is a non-empty string, otherwise record an issue and return ``None``.

    :param hard_fail: If True, raise :class:`ConfigParseError` immediately instead of appending to issues.
    """
    if isinstance(value, str) and value.strip():
        return value
    if hard_fail:
        raise ConfigParseError(f"{path} must be a non-empty string, got {type(value).__name__}")
    if issues is not None:
        issues.append(ConfigIssue(path, f"must be a non-empty string, got {type(value).__name__}"))
    return None


def _require_bool(value, path: str, issues: list[ConfigIssue]) -> bool | None:
    """Return ``value`` if it is a bool, otherwise record an issue and return ``None``."""
    if isinstance(value, bool):
        return value
    issues.append(ConfigIssue(path, f"must be a boolean, got {type(value).__name__}"))
    return None


def _require_int(value, path: str, issues: list[ConfigIssue]) -> int | None:
    """Return ``value`` coerced to int if possible, otherwise record an issue and return ``None``."""
    if isinstance(value, bool):
        issues.append(ConfigIssue(path, "must be an int, got bool"))
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        s = value.strip()
        if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
            try:
                return int(s)
            except ValueError:
                pass
    issues.append(ConfigIssue(path, f"must be an int, got {type(value).__name__}"))
    return None


def _require_float(value, path: str, issues: list[ConfigIssue]) -> float | None:
    """Return ``value`` coerced to float if possible, otherwise record an issue and return ``None``."""
    if isinstance(value, bool):
        issues.append(ConfigIssue(path, "must be a number, got bool"))
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())  # accepts "1e-6"
        except ValueError:
            issues.append(ConfigIssue(path, f"must be a number, got {value!r}"))
            return None
    issues.append(ConfigIssue(path, f"must be a number (int/float), got {type(value).__name__}"))
    return None


def _require_list_int(value, path: str, issues: list[ConfigIssue]) -> list[int]:
    """Return a list of positive ints parsed from ``value``, recording issues for any invalid entries."""
    seq = _require_list(value, path, issues)
    out: list[int] = []
    for i, v in enumerate(seq):
        iv = _require_int(v, f"{path}[{i}]", issues)
        if iv is not None:
            if iv < 1:
                issues.append(ConfigIssue(f"{path}[{i}]", f"must be >= 1, got {iv}"))
            out.append(iv)
    return out
