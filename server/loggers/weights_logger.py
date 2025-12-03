import os

import mlflow
import torch

from server.utils.utils import MLFlowConfig
from server.utils.utils import create_symlink


class WeightsLogger:
    def __init__(self, config: MLFlowConfig, run_id: str):
        self.config = config
        self.run_id = run_id

        self.best_metric_name = config.weights.best_metric
        self.best_metric_value: float | None = None

        self.weights_dir_name = config.artifact_structure.weights_dir

        self.base_weights_path = None  # will be set later
        self._initialize_paths()

    def _initialize_paths(self):
        run_artifact_uri = mlflow.get_artifact_uri()
        self.base_weights_path = os.path.join(run_artifact_uri, self.weights_dir_name)
        local_dir = self.base_weights_path.replace("file://", "")
        os.makedirs(local_dir, exist_ok=True)

    def _metric_is_better(self, metric_value: float) -> bool:
        """Return True if new metric is better than the current best."""
        if self.best_metric_value is None:
            return True

        return metric_value < self.best_metric_value

    def save_local_weights(self, model: torch.nn.Module, epoch: int) -> str:
        """Save model weights to the local artifact directory."""
        filename = self.config.weights.file_format.format(epoch=epoch)
        local_path = os.path.join(self.base_weights_path, filename)

        local_path = local_path.replace("file://", "")
        os.makedirs(os.path.dirname(local_path), exist_ok=True)

        torch.save(model.state_dict(), local_path)
        return local_path

    @staticmethod
    def log_weights_to_mlflow(local_path: str, artifact_subpath: str):
        """Upload a weight file to MLFlow artifacts."""
        mlflow.log_artifact(local_path, artifact_path=artifact_subpath)

    @staticmethod
    def update_symlinks(latest_path: str, best_path: str | None = None):
        """Create or update symlinks for latest and best weights."""
        local_dir = latest_path.replace("file://", "")
        local_dir = os.path.dirname(local_dir)

        create_symlink(target=os.path.basename(latest_path), link_path=os.path.join(local_dir, "latest.pth"))

        if best_path:
            create_symlink(target=os.path.basename(best_path), link_path=os.path.join(local_dir, "best.pth"))

    def log_weights(self, model: torch.nn.Module, epoch: int, metric_value: float):
        if not self.config.weights.enabled:
            return

        save_every_epoch = self.config.weights.log_each_epoch

        if save_every_epoch or self._metric_is_better(metric_value):

            local_path = self.save_local_weights(model, epoch)

            self.log_weights_to_mlflow(local_path, self.weights_dir_name)

            is_best = self._metric_is_better(metric_value)
            if is_best:
                self.best_metric_value = metric_value
                best_path = local_path
            else:
                best_path = None
            if self.config.weights.use_symlink_latest:
                self.update_symlinks(latest_path=local_path, best_path=best_path)