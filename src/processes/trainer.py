import json
import os
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from src.config_load.model_load import TrainingConfig
from src.prepare_dataset.utils import generate_unique_dir


class Trainer:
    def __init__(self,
                 model: nn.Module,
                 optimizer: torch.optim.Optimizer,
                 loss_function: nn.Module,
                 train_metrics: dict,
                 val_metrics: dict,
                 device: str,
                 scheduler = None,
                 mixed_precision: bool = True,
                 start_epoch: int = 1,
                 experiment_name: str = "U-Net",
                 experiments_path: str = None,
                 load_model: bool = False) -> None:
        """

        :param model:
        :param optimizer:
        :param loss_function:
        :param train_metrics:
        :param val_metrics:
        :param device:
        :param scheduler:
        :param mixed_precision:
        :param start_epoch:
        :param experiment_name:
        :param experiments_path:
        :param load_model:
        """
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.loss_function = loss_function
        self.train_metrics = train_metrics
        self.val_metrics = val_metrics
        self.scheduler = scheduler
        self.mixed_precision = mixed_precision
        self.scaler = torch.amp.GradScaler(device=device, enabled=mixed_precision)
        self.best_val_score = 0.0
        self.start_epoch: int = start_epoch
        self.experiment_name = experiment_name
        self.experiments_path = experiments_path
        if not load_model:
            self.experiment_dir = self.create_experiment_dir()
        else:
            self.experiment_dir = os.path.join(self.experiments_path, self.experiment_name)

    def create_experiment_dir(self):
        """

        :return:
        """
        self.experiment_dir: str = generate_unique_dir(base_path=self.experiments_path, name=self.experiment_name)

        for folder in ["weights", "metrics", "checkpoints"]:
            Path(self.experiment_dir, folder).mkdir(parents=True, exist_ok=True)

        print(f"[EXPERIMENT] Directory created at: {self.experiment_dir}")
        return self.experiment_dir

    def save_checkpoint(self, epoch: int, filename: str, best_metric: float):
        """

        :param epoch:
        :param filename:
        :param best_metric:
        :return:
        """
        checkpoint = {
            "epoch": epoch,
            "best_metric": best_metric,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler else None,
            "scaler": self.scaler.state_dict() if self.scaler else None,
        }

        path = Path(self.experiment_dir) / "checkpoints" / filename
        torch.save(checkpoint, path)

    def save_metrics(self, metrics: dict, epoch: int, filename: str):
        """

        :param metrics:
        :param epoch:
        :param filename:
        :return:
        """
        metrics_dict = {
            "epoch": epoch,
            "metrics": metrics
        }

        path = Path(self.experiment_dir) / "metrics" / filename
        with open(path, "w") as f:
            json.dump(metrics_dict, f, indent=4)

    def load_checkpoint(self, path: str) -> None:
        """

        :param path:
        :return:
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.best_val_score = checkpoint["best_metric"]
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        if self.scaler and checkpoint.get("scaler"):
            self.scaler.load_state_dict(checkpoint["scaler"])
        if self.scheduler and checkpoint.get("scheduler"):
            self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.start_epoch = checkpoint["epoch"] + 1
        print(f"[CHECKPOINT] Loaded checkpoint from epoch {self.start_epoch}")

    def train_one_epoch(self, data_loader):
        """

        :param data_loader:
        :return:
        """
        self.model.train()

        running_loss: float = 0.0
        total_batches: int = len(data_loader)

        metrics_sum = {name: {"mean": 0.0, "per_class": {}} for name in self.train_metrics}
        sample_num_classes = None

        index: float = 1.0
        pbar = tqdm(data_loader, desc="Training", leave=False)
        for images, masks in pbar:

            images = images.to(self.device)
            masks = masks.to(self.device)

            if sample_num_classes is None:
                sample_num_classes = self.model(images).size(1)

            self.optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=self.mixed_precision):
                outputs = self.model(images)
                loss = self.loss_function(outputs, masks)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            running_loss += loss.item()

            with torch.no_grad():
                for metric_name, metric_function in self.train_metrics.items():

                    metric_dict = metric_function(outputs, masks, num_classes=sample_num_classes)
                    mean_value = float(metric_dict["mean"])
                    metrics_sum[metric_name]["mean"] += mean_value

                    for cls_idx, cls_value in metric_dict["per_class"].items():
                        cls_value = float(cls_value)
                        if cls_idx not in metrics_sum[metric_name]["per_class"]:
                            metrics_sum[metric_name]["per_class"][cls_idx] = 0.0
                        metrics_sum[metric_name]["per_class"][cls_idx] += cls_value

            pbar.set_postfix({"loss": running_loss / index})
            index += 1.0

        epoch_loss = running_loss / total_batches

        epoch_metrics = {}
        for name in self.train_metrics:
            per_class_avg = {cls: total / total_batches for cls, total in metrics_sum[name]["per_class"].items()}
            mean_avg = metrics_sum[name]["mean"] / total_batches
            epoch_metrics[name] = {"mean": mean_avg, "per_class": per_class_avg}

        return epoch_loss, epoch_metrics

    def validate_one_epoch(self, data_loader):
        self.model.eval()

        running_loss: float = 0.0
        total_batches: int = len(data_loader)

        metrics_sum = {name: {"mean": 0.0, "per_class": {}} for name in self.val_metrics}
        sample_num_classes = None

        with torch.no_grad():
            pbar = tqdm(data_loader, desc="Validating", leave=False)
            for images, masks in pbar:
                images = images.to(self.device)
                masks = masks.to(self.device)

                if sample_num_classes is None:
                    sample_num_classes = self.model(images).size(1)

                with torch.amp.autocast("cuda", enabled=self.mixed_precision):
                    outputs = self.model(images)
                    loss = self.loss_function(outputs, masks)

                running_loss += loss.item()

                for metric_name, metric_function in self.val_metrics.items():
                    metric_dict = metric_function(outputs, masks, num_classes=sample_num_classes)
                    mean_value = float(metric_dict["mean"])
                    metrics_sum[metric_name]["mean"] += mean_value

                    for cls_idx, cls_value in metric_dict["per_class"].items():
                        cls_value = float(cls_value)
                        if cls_idx not in metrics_sum[metric_name]["per_class"]:
                            metrics_sum[metric_name]["per_class"][cls_idx] = 0.0
                        metrics_sum[metric_name]["per_class"][cls_idx] += cls_value

        epoch_loss = running_loss / total_batches

        epoch_metrics = {}
        for name in self.val_metrics:
            per_class_avg = {cls: total / total_batches for cls, total in metrics_sum[name]["per_class"].items()}
            mean_avg = metrics_sum[name]["mean"] / total_batches
            epoch_metrics[name] = {"mean": mean_avg, "per_class": per_class_avg}

        return epoch_loss, epoch_metrics

    def fit(self, train_loader, val_loader, epochs: int):
        train_metric_names = list(self.train_metrics.keys())
        val_metric_names = list(self.val_metrics.keys())
        self.best_val_score = float("inf")
        self.start_epoch = getattr(self, "start_epoch", 1)

        for epoch in range(self.start_epoch, epochs + 1):
            print(f"\n===== Epoch {epoch}/{epochs} =====")

            train_loss, train_metrics = self.train_one_epoch(train_loader)
            val_loss, val_metrics = self.validate_one_epoch(val_loader)

            train_metrics_str = " | ".join(f"{name}: {train_metrics[name]['mean']:.4f}" for name in train_metric_names)
            val_metrics_str = " | ".join(f"{name}: {val_metrics[name]['mean']:.4f}" for name in val_metric_names)

            print(f"[TRAIN] loss: {train_loss:.4f} | {train_metrics_str}")
            print(f"[VAL]   loss: {val_loss:.4f} | {val_metrics_str}")

            if self.scheduler is not None:
                self.scheduler.step()

            current_lr = self.optimizer.param_groups[0]["lr"]
            print(f"Current LR: {current_lr:.6e}")

            metrics_payload = {
                "train": {"loss": train_loss, "metrics": train_metrics},
                "val": {"loss": val_loss, "metrics": val_metrics}
            }
            self.save_metrics(metrics_payload, epoch, f"epoch_{epoch}.json")

            weight_path = f"epoch_{epoch}.pth"
            torch.save(self.model.state_dict(), os.path.join(self.experiment_dir, "weights", weight_path))

            checkpoint_name = f"checkpoint_epoch_{epoch}.pth"
            self.save_checkpoint(epoch, checkpoint_name, val_loss)

            if val_loss < self.best_val_score:
                self.best_val_score = val_loss
                best_path = os.path.join(self.experiment_dir, "weights", "best_model.pth")
                torch.save(self.model.state_dict(), best_path)
                checkpoint_name = f"best_checkpoint.pth"
                self.save_checkpoint(epoch, checkpoint_name, val_loss)

        print("\nTraining complete.")
        print(f"Best validation loss: {self.best_val_score:.4f}")

    def print_info(self, training_config: TrainingConfig) -> None:
        print("\n" + "=" * 60)
        print("                TRAINING CONFIGURATION SUMMARY")
        print("=" * 60)
        print(f"Device:                     {self.device} {'(CUDA available)' if torch.cuda.is_available() else ''}")

        if self.device.type == "cuda":
            print(f"CUDA Device:                {torch.cuda.get_device_name(self.device)}")
            print(f"GPU Memory Allocated:       {torch.cuda.memory_allocated(self.device) / 1024 ** 2:.2f} MB")
            print(f"GPU Memory Reserved:        {torch.cuda.memory_reserved(self.device) / 1024 ** 2:.2f} MB")
        print("\nMODEL:")
        print(f"Model class:                {self.model.__class__.__name__}")
        print(f"Total parameters:           {sum(p.numel() for p in self.model.parameters()):,}")
        print("\nOPTIMIZER:")
        print(f"Optimizer:                  {self.optimizer.__class__.__name__}")
        for i, group in enumerate(self.optimizer.param_groups):
            lr = group.get('lr', None)
            wd = group.get('weight_decay', None)
            print(f"  Param group {i}:  lr={lr}, weight_decay={wd}")
        print("\nSCHEDULER:")
        if self.scheduler is None:
            print("Scheduler:                   None")
        else:
            print(f"Scheduler:                  {self.scheduler.__class__.__name__}")
        print("\nMIXED PRECISION:")
        print(f"AMP enabled:                {self.mixed_precision}")
        print(f"GradScaler active:          {type(self.scaler).__name__ if self.scaler else 'None'}")
        print("\nMETRICS & LOSS:")
        print(f"Loss function:              {self.loss_function.__class__.__name__}")
        print(f"Metrics:                    {list(self.train_metrics.keys())}")
        print("\nTRAINING INFO:")
        print(f"Epochs:                     {training_config.epochs}")
        print(f"Mixed Precision:            {training_config.mixed_precision}")
        print(f"Save Best On:               {training_config.save_best_on}")
        print(f"Early Stopping:             {training_config.early_stopping}")
        print(f"Early Stopping patience:    {training_config.early_stopping_patience}")

        print("=" * 60 + "\n")
