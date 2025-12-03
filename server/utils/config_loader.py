from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG_PATH = PROJECT_ROOT = Path(__file__).resolve().parents[2] / 'config' / 'mlflow_config.yaml'


@dataclass
class ServerConfig:
    host: str # IP for sever
    port: int # Port of server
    workers: int # For Gunicorn
    enable_ui: bool # If display UI

@dataclass
class ExperimentConfig:
    base_name: str # Name of experiment
    append_timestamp: bool #
    auto_create: bool

@dataclass
class RunConfig:
    auto_name: bool
    name_format: str
    add_tags: dict[str, str]

@dataclass
class LoggingConfig:
    log_params: bool
    log_metrics: bool
    log_artifacts: bool
    log_system_info: bool

@dataclass
class MetricConfig:
    train: list[str]
    val: list[str]
    frequency: int

@dataclass
class WeightsConfig:
    enabled: bool
    log_each_epoch: bool
    file_format: str
    save_best_only: bool
    best_metric: str
    use_symlink_latest: bool

@dataclass
class ModelLoggingConfig:
    log_architecture: bool
    log_source_code: bool
    log_config_file: bool

@dataclass
class TrainingLoggingConfig:
    log_augmentation_settings: bool
    log_optimizer_settings: bool
    log_scheduler_settings: bool

@dataclass
class ArtifactsConfig:
    save_plots: bool
    save_prediction_examples: bool
    save_confusion_matrix: bool
    save_tensorboard_logs: bool

@dataclass
class ArtifactStructureConfig:
    weights_dir: str
    plots_dir: str
    samples_dir: str
    logs_dir: str

@dataclass
class MLFlowConfig:
    tracking_uri: str
    artifact_root: str

    server: ServerConfig
    experiment: ExperimentConfig
    run: RunConfig

    logging: LoggingConfig
    metrics: MetricConfig
    weights: WeightsConfig

    model_logging: ModelLoggingConfig
    training: TrainingLoggingConfig

    artifacts: ArtifactsConfig
    artifact_structure: ArtifactStructureConfig


def load_mlflow_config() -> MLFlowConfig:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    cfg = MLFlowConfig(
        tracking_uri=raw["tracking_uri"],
        artifact_root=raw["artifact_root"],

        server=ServerConfig(**raw["server"]),
        experiment=ExperimentConfig(**raw["experiment"]),
        run=RunConfig(**raw["run"]),

        logging=LoggingConfig(**raw["logging"]),

        metrics=MetricConfig(
            train=raw["metrics"]["train"],
            val=raw["metrics"]["val"],
            frequency=raw["metric_frequency"]["steps"]
        ),

        weights=WeightsConfig(**raw["weights"]),
        model_logging=ModelLoggingConfig(**raw["model_logging"]),
        training=TrainingLoggingConfig(**raw["training"]),

        artifacts=ArtifactsConfig(**raw["artifacts"]),
        artifact_structure=ArtifactStructureConfig(**raw["artifact_structure"])
    )

    return cfg
