import datetime
import os

import mlflow
from mlflow.tracking import MlflowClient

from server.utils.config_loader import *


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