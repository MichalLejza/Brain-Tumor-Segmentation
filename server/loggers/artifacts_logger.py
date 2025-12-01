import os
from typing import List, Optional

import matplotlib.pyplot as plt
import mlflow

from server.utils.utils import MLFlowConfig


class ArtifactsManager:
    """
    Handles saving and logging various artifacts to MLflow, including:
    - learning curves
    - prediction samples (input, GT mask, predicted mask)
    - model architecture summary
    - config files
    """

    def __init__(self, config: MLFlowConfig):
        self.config = config

        # Artifact subdirectories from config
        self.plots_dir = config.artifact_structure.plots_dir
        self.samples_dir = config.artifact_structure.samples_dir
        self.logs_dir = config.artifact_structure.logs_dir

        # Resolve artifact URIs into local paths
        base_uri = mlflow.get_artifact_uri()

        self.local_plots_path = os.path.join(base_uri, self.plots_dir).replace("file://", "")
        self.local_samples_path = os.path.join(base_uri, self.samples_dir).replace("file://", "")
        self.local_logs_path = os.path.join(base_uri, self.logs_dir).replace("file://", "")

        os.makedirs(self.local_plots_path, exist_ok=True)
        os.makedirs(self.local_samples_path, exist_ok=True)
        os.makedirs(self.local_logs_path, exist_ok=True)

    # ------------------------------------------------------------------
    # Learning curves
    # ------------------------------------------------------------------

    def log_learning_curve(self,
                           epochs: List[int],
                           train_loss: List[float],
                           val_loss: List[float],
                           train_dice: Optional[List[float]] = None,
                           val_dice: Optional[List[float]] = None):
        """
        Saves a PNG plot with learning curves and logs it to MLflow.
        """

        if not self.config.artifacts.save_plots:
            return

        plt.figure(figsize=(10, 6))

        # Loss curves
        plt.plot(epochs, train_loss, label='Train Loss', color='blue')
        plt.plot(epochs, val_loss, label='Val Loss', color='orange')

        # Dice curves
        if train_dice is not None:
            plt.plot(epochs, train_dice, label='Train Dice', color='green')
        if val_dice is not None:
            plt.plot(epochs, val_dice, label='Val Dice', color='red')

        plt.xlabel("Epoch")
        plt.ylabel("Metric Value")
        plt.title("Learning Curves")
        plt.grid(True)
        plt.legend()

        file_path = os.path.join(self.local_plots_path, "learning_curve.png")
        plt.savefig(file_path)
        plt.close()

        mlflow.log_artifact(file_path, artifact_path=self.plots_dir)
