import datetime
import os
from dataclasses import dataclass
from pathlib import Path

import mlflow
import yaml
from mlflow.tracking import MlflowClient


CONFIG_PATH = PROJECT_ROOT = Path(__file__).resolve().parents[2] / 'config' / 'mlflow_config.yaml'


@dataclass
class ServerConfig:
    host: str
    port: int
    workers: int
    enable_ui: bool


@dataclass
class ExperimentConfig:
    base_name: str
    append_timestamp: bool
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


def create_symlink(target: str, link_path: str) -> None:
    if os.path.islink(link_path) or os.path.exists(link_path):
        try:
            os.remove(link_path)
        except OSError:
            pass

    try:
        os.symlink(target, link_path)
    except OSError:
        try:
            import shutil
            shutil.copy2(target, link_path)
        except Exception as e:
            print(f"[WARNING] Unable to create symlink or copy file: {e}")


def get_timestamp() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def build_experiment_name(experiment_cfg: ExperimentConfig) -> str:
    name = experiment_cfg.base_name
    if experiment_cfg.append_timestamp:
        name = f"{name}-{get_timestamp()}"
    return name


def set_tracking_uri(config: MLFlowConfig) -> None:
    mlflow.set_tracking_uri(config.tracking_uri)


def get_or_create_experiment(config: MLFlowConfig) -> str:
    set_tracking_uri(config)
    client = MlflowClient()
    experiment_name = build_experiment_name(config.experiment)
    existing = client.get_experiment_by_name(experiment_name)

    if existing is not None:
        return existing.experiment_id

    if not config.experiment.auto_create:
        raise ValueError(f"Experiment '{experiment_name}' does not exist and `auto_create` is set to False.")

    experiment_id = client.create_experiment(name=experiment_name, artifact_location=config.artifact_root)
    return experiment_id


def format_run_name(name_format: str, model_name: str) -> str:
    return name_format.format(model_name=model_name, timestamp=get_timestamp())