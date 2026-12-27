from dataclasses import dataclass


@dataclass
class ModelConfig:
    """
    U-Net architecture configuration.

    Defines the structural parameters of the U-Net model, including channel
    widths at each stage of the encoder and decoder, bottleneck size, and
    strategies for weight initialization, normalization, and dropout.

    Attributes:
        input_channels: Number of input tensor channels. In this case, equals 4.
        output_classes: Number of segmentation classes predicted by the final (4).
        encoder_channels: Feature-map widths for each downsampling stage of the encoder.
        middle_channels: Number of channels in the bottleneck / middle block
            (e.g. 1024).
        decoder_channels: Feature-map widths for each upsampling stage of the
            decoder (e.g. [512, 256, 128, 64]).
        initializer: Raw dict from config containing the chosen weight
            initialization strategy (``type`` key) and its per-strategy
            parameters (``types`` sub-dict). Supported strategies: ``he``,
            ``xavier``, ``orthogonal``.
        normalization: Raw dict from config specifying the normalization layer
            applied throughout the network (``type`` key: ``batch`` or
            ``instance``) and its per-strategy parameters (``types`` sub-dict).
        dropout: Raw dict from config with a single ``rate`` key holding the
            dropout probability applied in configured blocks.
    """

    input_channels: int
    output_classes: int
    encoder_channels: list[int]
    middle_channels: int
    decoder_channels: list[int]
    initializer: dict
    normalization: dict
    dropout: dict


@dataclass
class ActivationConfig:
    """Activation-function configuration for encoder and decoder.

    Stores the chosen activation function and its hyperparameters separately
    for the encoder and decoder paths, allowing asymmetric configurations.

    Attributes:
        encoder: Raw dict from config describing the encoder activation.
            Contains a ``type`` key (e.g. ``relu``, ``silu``, ``elu``) and a
            ``types`` sub-dict with per-activation hyperparameters (e.g.
            ``inplace``, ``alpha``).
        decoder: Raw dict from config describing the decoder activation.
            Same structure as ``encoder``.
    """

    encoder: dict
    decoder: dict


@dataclass
class LossConfig:
    """Training loss function configuration.

    Specifies which loss function is active during training and retains the
    full parameter set for every supported loss variant so that the builder
    can construct the correct object without reparsing the config file.

    Attributes:
        type: Identifier of the active loss function. One of ``dice``,
            ``focal``, or ``combined``.
        types: Raw dict mapping each loss variant name to its hyperparameters.
            ``dice`` exposes ``eps``; ``focal`` exposes ``gamma``; ``combined``
            exposes ``dice_weight`` and ``focal_weight`` (must sum to 1.0).
    """

    type: str
    types: dict


@dataclass
class MetricConfig:
    """Ordered list of evaluation metrics for a single pipeline stage.

    Used for both training and validation metric sets. Each entry is a string
    key that the metric registry resolves to a callable.

    Attributes:
        metrics: Ordered list of metric identifiers to compute, e.g.
            ``["dice_score", "iou_score", "precision", "recall"]``.
            Validation sets may additionally include heavier metrics such as
            ``hd95`` (Hausdorff Distance 95th percentile).
    """

    metrics: list[str]


@dataclass
class OptimizerConfig:
    """Gradient-descent optimizer configuration.

    Selects an optimizer and carries the hyperparameter blocks for all
    supported variants so the builder can instantiate the correct one.

    Attributes:
        type: Identifier of the active optimizer. One of ``adam``, ``sgd``,
            or ``rmsprop``.
        optimizers: Raw dict mapping each optimizer name to its
            hyperparameters. ``adam`` exposes ``lr``, ``weight_decay``,
            ``betas``; ``sgd`` exposes ``lr``, ``momentum``, ``weight_decay``;
            ``rmsprop`` exposes ``lr``, ``alpha``, ``momentum``,
            ``weight_decay``.
    """

    type: str
    optimizers: dict


@dataclass
class SchedulerConfig:
    """Learning-rate scheduler configuration.

    Selects a scheduler and carries hyperparameter blocks for all supported
    variants so the builder can instantiate the correct one.

    Attributes:
        type: Identifier of the active scheduler. One of ``cosine`` or
            ``one_cycle``.
        schedulers: Dict mapping each scheduler name to its hyperparameters.
            ``cosine`` exposes ``min_lr``; ``one_cycle`` exposes ``max_lr``,
            ``pct_start``, ``div_factor``, and ``final_div_factor``.
    """

    type: str
    schedulers: dict[str, dict]


@dataclass
class TrainingConfig:
    """Runtime training-loop configuration.

    Controls the high-level behaviour of the training process: duration,
    hardware target, numerical precision, checkpointing strategy, and early
    stopping.

    Attributes:
        epochs: Maximum number of training epochs (must be >= 1).
        mixed_precision: When ``True``, enables PyTorch Automatic Mixed
            Precision (AMP) via ``torch.cuda.amp`` for faster GPU training.
        save_best_on: Metric key used to determine the "best" checkpoint.
            The model weights are persisted whenever this metric improves on
            the validation set (e.g. ``"dice_score"``).
        early_stopping: When ``True``, training is halted if the monitored
            metric does not improve for ``early_stopping_patience`` consecutive
            epochs.
        early_stopping_patience: Number of epochs without improvement before
            training is stopped early (must be >= 0).
        device: PyTorch device string used for all tensors and the model
            (e.g. ``"cuda"`` or ``"cpu"``).
    """

    epochs: int
    mixed_precision: bool
    save_best_on: str
    early_stopping: bool
    early_stopping_patience: int
    device: str


@dataclass
class PathsConfig:
    """Filesystem paths for a single dataset variant (raw / processed / sample).

    All paths are absolute strings constructed by joining ``data_path`` from
    ``config.yaml`` with the relative subdirectory specified in the
    corresponding YAML block.

    Attributes:
        raw_dir: Root directory of this dataset variant (e.g. the ``raw`` or
            ``processed`` folder).
        train_dir: Subdirectory containing training-split data.
        val_dir: Subdirectory containing validation-split data.
        test_dir: Subdirectory containing test-split data.
    """

    raw_dir: str
    train_dir: str
    test_dir: str
    val_dir: str


@dataclass
class DataPercentConfig:
    """Fraction of each dataset split to load during an experiment.

    Allows running quick sanity checks or ablations on a subset of the data
    without modifying the dataset on disk. All values must be in [0.0, 1.0].

    Attributes:
        train: Fraction of training samples to use (1.0 = full split).
        val: Fraction of validation samples to use (1.0 = full split).
        test: Fraction of test samples to use (1.0 = full split).
    """

    train: float
    test: float
    val: float


@dataclass
class TransformsConfig:
    """Ordered sequence of image transforms / augmentations for one split.

    Each element in ``transforms`` is a raw dict that must contain at least a
    ``name`` key identifying the transform class. Additional keys are
    transform-specific keyword arguments (e.g. ``height``, ``width``, ``p``).

    Attributes:
        transforms: List of transform specification dicts as parsed directly
            from the ``train_transform``, ``val_transform``, or
            ``test_transform`` YAML sequences.
    """

    transforms: list[dict]


@dataclass
class DataLoaderConfig:
    """PyTorch DataLoader construction parameters for one dataset split.

    Mirrors the arguments accepted by ``torch.utils.data.DataLoader``. Each
    split (train / val / test) has its own instance so that, for example, the
    training loader can shuffle and drop the last incomplete batch while the
    test loader uses a batch size of 1 and no shuffling.

    Attributes:
        batch_size: Number of samples per batch (must be >= 1).
        shuffle: Whether to reshuffle samples at the start of each epoch.
        num_workers: Number of subprocesses used for data loading (0 = main
            process only).
        pin_memory: When ``True``, tensors are copied into CUDA pinned memory
            before returning, which speeds up host-to-GPU transfers.
        persistent_workers: When ``True``, worker processes are kept alive
            between epochs (requires ``num_workers >= 1``).
        prefetch_factor: Number of batches loaded in advance by each worker.
        drop_last: When ``True``, the last incomplete batch is discarded so
            that all batches have exactly ``batch_size`` samples.
    """

    batch_size: int
    shuffle: bool
    num_workers: int
    pin_memory: bool
    persistent_workers: bool
    prefetch_factor: int
    drop_last: bool


@dataclass
class ConfigContent:
    """Top-level container holding all parsed and validated configuration.

    Produced by ``yaml_parser.load_config`` after the entire ``config.yaml`` file
    has been parsed and validated. Grouping every sub-configuration into a
    single object gives downstream components a single import point and
    enables static type checking across the whole configuration surface.

    Note:
        ``data_path`` (the root data directory) is attached as a dynamic
        attribute by ``load_config`` after construction and is therefore not
        declared as a dataclass field.

    Attributes:
        raw_dirs: Paths to raw (unprocessed) MRI data splits.
        processed_dirs: Paths to preprocessed data splits (NIfTI → NumPy).
        sample_dirs: Paths to the reduced sample dataset used for quick
            experiments and sanity checks.
        dataset_percent: Fraction of each split to load at runtime.
        train_transforms: Ordered augmentation pipeline applied to training
            samples (includes stochastic transforms).
        val_transforms: Deterministic transform pipeline applied to validation
            samples (no augmentation).
        test_transforms: Deterministic transform pipeline applied to test
            samples (mirrors validation pipeline).
        train_loader: DataLoader parameters for the training split.
        val_loader: DataLoader parameters for the validation split.
        test_loader: DataLoader parameters for the test split.
        model: U-Net architecture parameters.
        activations: Activation-function selection for encoder and decoder.
        loss: Loss function selection and hyperparameters.
        metrics: Metrics computed and logged during training.
        val_metrics: Metrics computed and logged during validation (may
            include heavier metrics such as HD95).
        optimizer: Optimizer selection and hyperparameters.
        scheduler: Learning-rate scheduler selection and hyperparameters.
        training: Runtime training-loop parameters (epochs, device, etc.).
        data_path: Root directory of all data; every ``*_dir`` above is relative to it.
    """

    raw_dirs: PathsConfig
    processed_dirs: PathsConfig
    sample_dirs: PathsConfig
    dataset_percent: DataPercentConfig
    train_transforms: TransformsConfig
    val_transforms: TransformsConfig
    test_transforms: TransformsConfig
    train_loader: DataLoaderConfig
    val_loader: DataLoaderConfig
    test_loader: DataLoaderConfig
    model: ModelConfig
    activations: ActivationConfig
    loss: LossConfig
    metrics: MetricConfig
    val_metrics: MetricConfig
    optimizer: OptimizerConfig
    scheduler: SchedulerConfig
    training: TrainingConfig
    data_path: str
