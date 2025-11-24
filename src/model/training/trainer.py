from typing import Optional

import torch
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader


class Trainer:
    def __init__(self,
                 model: nn.Module,
                 optimizer: torch.optim.Optimizer,
                 loss_function: nn.Module,
                 metrics: dict,
                 device: torch.device,
                 scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                 mixed_precision: bool = True,
                 weights_path: str = None
                 ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.loss_function = loss_function
        self.metrics = metrics
        self.device = device
        self.scheduler = scheduler
        self.mixed_precision = mixed_precision
        self.weights_path = weights_path
        self.scaler = GradScaler(enabled=mixed_precision)
        self.best_val_score = 0.0

    def train_one_epoch(self, data_loader):
        self.model.train()
        running_loss = 0.0
        metrics_sum = {name: 0.0 for name in self.metrics}
        total_batches = len(data_loader)

        for batch_idx, (images, masks) in enumerate(data_loader):
            images = images.to(self.device)
            masks = masks.to(self.device)

            self.optimizer.zero_grad()

            with autocast(enabled=self.mixed_precision):
                outputs = self.model(images)
                loss = self.loss_function(outputs, masks)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            running_loss += loss.item()

            with torch.no_grad():
                for name, metric_function in self.metrics.items():
                    if "multiclass" in name:
                        metric_value = metric_function(outputs, masks, num_classes=outputs.size(1))
                    else:
                        metric_value = metric_function(outputs, masks)
                    metrics_sum[name] += metric_value.item()

        epoch_loss = running_loss / total_batches
        epoch_metrics = {name: value / total_batches for name, value in metrics_sum.items()}
        return epoch_loss, epoch_metrics

    def validate_one_epoch(self, data_loader):
        self.model.eval()
        running_loss = 0.0
        metrics_sum = {name: 0.0 for name in self.metrics}
        total_batches = len(data_loader)

        with torch.no_grad():
            for images, masks in data_loader:
                images = images.to(self.device)
                masks = masks.to(self.device)

                with autocast(enabled=self.mixed_precision):
                    outputs = self.model(images)
                    loss = self.loss_function(outputs, masks)
                running_loss += loss.item()

                for name, metric_function in self.metrics.items():
                    if "multiclass" in name:
                        metric_value = metric_function(outputs, masks, num_classes=outputs.size(1))
                    else:
                        metric_value = metric_function(outputs, masks)
                    metrics_sum[name] += metric_value.item()
        epoch_loss = running_loss / total_batches
        epoch_metrics = {name: value / total_batches for name, value in metrics_sum.items()}
        return epoch_loss, epoch_metrics

