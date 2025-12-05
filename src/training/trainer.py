import torch
from torch import nn
from tqdm import tqdm
from src.config_load.model_load import Training


class Trainer:
    def __init__(self,
                 model: nn.Module,
                 optimizer: torch.optim.Optimizer,
                 loss_function: nn.Module,
                 metrics: dict,
                 device: str,
                 scheduler = None,
                 mixed_precision: bool = True,
                 weights_path: str = None
                 ) -> None:
        """

        :param model:
        :param optimizer:
        :param loss_function:
        :param metrics:
        :param device:
        :param scheduler:
        :param mixed_precision:
        :param weights_path:
        """

        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.loss_function = loss_function
        self.metrics = metrics
        self.scheduler = scheduler
        self.mixed_precision = mixed_precision
        self.weights_path = weights_path
        self.scaler = torch.amp.GradScaler(device=device, enabled=mixed_precision)
        self.best_val_score = 0.0

    def train_one_epoch(self, data_loader):
        self.model.train()
        running_loss = 0.0
        metrics_sum = {name: 0.0 for name in self.metrics}
        total_batches = len(data_loader)

        index: float = 1.0
        pbar = tqdm(data_loader, desc="Training", leave=False)
        for images, masks in pbar:
            images = images.to(self.device)
            masks = masks.to(self.device)

            self.optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=self.mixed_precision):
                outputs = self.model(images)
                loss = self.loss_function(outputs, masks)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            running_loss += loss.item()

            with torch.no_grad():
                for name, metric_function in self.metrics.items():
                    metric_value = metric_function(outputs, masks, num_classes=outputs.size(1))
                    metrics_sum[name] += metric_value.item()
            pbar.set_postfix({"loss": running_loss / index})
            index += 1.0


        epoch_loss = running_loss / total_batches
        epoch_metrics = {name: value / total_batches for name, value in metrics_sum.items()}
        return epoch_loss, epoch_metrics

    def validate_one_epoch(self, data_loader):
        self.model.eval()
        running_loss = 0.0
        metrics_sum = {name: 0.0 for name in self.metrics}
        total_batches = len(data_loader)

        with torch.no_grad():
            pbar = tqdm(data_loader, desc="Validating", leave=False)
            for images, masks in pbar:
                images = images.to(self.device)
                masks = masks.to(self.device)

                with torch.amp.autocast("cuda", enabled=self.mixed_precision):
                    outputs = self.model(images)
                    loss = self.loss_function(outputs, masks)
                running_loss += loss.item()

                for name, metric_function in self.metrics.items():
                    metric_value = metric_function(outputs, masks, num_classes=outputs.size(1))
                    metrics_sum[name] += metric_value.item()
        epoch_loss = running_loss / total_batches
        epoch_metrics = {name: value / total_batches for name, value in metrics_sum.items()}
        return epoch_loss, epoch_metrics

    def fit(self, train_loader, val_loader, epochs: int):

        metric_names = list(self.metrics.keys())

        for epoch in range(1, epochs + 1):
            print(f"\n===== Epoch {epoch}/{epochs} =====")

            train_loss, train_metrics = self.train_one_epoch(train_loader)
            val_loss, val_metrics = self.validate_one_epoch(val_loader)

            train_metrics_str = " | ".join(
                f"{m}: {train_metrics.get(m, float('nan')):.4f}"
                for m in metric_names
            )

            print(f"[TRAIN] loss: {train_loss:.4f} | {train_metrics_str}")

            val_metrics_str = " | ".join(
                f"{m}: {val_metrics.get(m, float('nan')):.4f}"
                for m in metric_names
            )

            print(f"[VAL]   loss: {val_loss:.4f} | {val_metrics_str}")

            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            current_lr = self.optimizer.param_groups[0]["lr"]
            print(f"Current LR: {current_lr:.6e}")

            if metric_names:
                main_metric = metric_names[0]
                val_score = val_metrics.get(main_metric, float("-inf"))
            else:
                val_score = -val_loss

            if val_score > self.best_val_score:
                self.best_val_score = val_score

        print("\nTraining complete.")
        print(f"Best validation metric: {self.best_val_score:.4f}")

    def run_inference(self, image: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        if image.ndim == 3:
            image = image.unsqueeze(0)
        image = image.to(self.device)

        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=self.mixed_precision):
                logits = self.model(image)

        predictions = torch.argmax(logits, dim=1)
        return predictions.squeeze().cpu()

    def print_info(self, training_config: Training) -> None:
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
        print(f"Metrics:                    {list(self.metrics.keys())}")
        print("\nTRAINING INFO:")
        print(f"Epochs:                     {training_config.epochs}")
        print(f"Mixed Precision:            {training_config.mixed_precision}")
        print(f"Save Best On:               {training_config.save_best_on}")
        print(f"Early Stopping:             {training_config.early_stopping}")
        print(f"Early Stopping patience:    {training_config.early_stopping_patience}")

        print("=" * 60 + "\n")
