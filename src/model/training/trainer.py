import torch
from torch import nn
from torch.cuda.amp import autocast
from tqdm import tqdm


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

        pbar = tqdm(data_loader, desc="Training", leave=False)
        for images, masks in pbar:
            images = images.to(self.device)
            masks = masks.to(self.device)

            self.optimizer.zero_grad()

            with autocast(enabled=self.mixed_precision):
                outputs = self.model(images)
                loss = self.loss_function(outputs, masks)

            if torch.isnan(loss) or torch.isinf(loss):
                print("\n====================== ERROR: NaN/Inf LOSS DETECTED ======================")
                print(f"Images min/max: {images.min().item()} / {images.max().item()}")
                print(f"Masks unique: {torch.unique(masks)}")
                print(f"Outputs min/max: {outputs.min().item()} / {outputs.max().item()}")

                print("Checking for NaN/Inf in images:", torch.isnan(images).any().item(),
                      torch.isinf(images).any().item())
                print("Checking for NaN/Inf in masks:", torch.isnan(masks).any().item(),
                      torch.isinf(masks).any().item())
                print("Checking for NaN/Inf in outputs:", torch.isnan(outputs).any().item(),
                      torch.isinf(outputs).any().item())

                print("==========================================================================\n")
                raise ValueError("NaN/Inf detected in LOSS. Stopping training.")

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
            pbar.set_postfix({"loss": loss.item()})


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

    def save_checkpoint(self, val_score):
        checkpoint = {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "best_val_score": val_score,
        }
        torch.save(checkpoint, self.weights_path)
        print("Checkpoint saved")

    def load_checkpoint(self):
        checkpoint = torch.load(self.weights_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.best_val_score = checkpoint["best_val_score"]
        print("Checkpoint loaded")

    def fit(self, train_loader, val_loader, epochs: int):
        for _ in range(1, epochs + 1):
            train_loss, train_metrics = self.train_one_epoch(train_loader)
            val_loss, val_metrics = self.validate_one_epoch(val_loader)

            print(f"[TRAIN] loss: {train_loss:.4f} | " +
                  " | ".join([f"{k}: {v:.4f}" for k, v in train_metrics.items()]))

            print(f"[VAL]   loss: {val_loss:.4f} | " +
                  " | ".join([f"{k}: {v:.4f}" for k, v in val_metrics.items()]))

            if self.scheduler is not None:
                self.scheduler.step(val_loss)

            main_metric_name = list(val_metrics.keys())[0]
            val_score = val_metrics[main_metric_name]

            if val_score > self.best_val_score:
                self.best_val_score = val_score
                # self.save_checkpoint(val_score)

        print("\nTraining complete.")
        print(f"Best validation metric: {self.best_val_score:.4f}")

    def run_inference(self,
                      image: torch.Tensor,
                      threshold: float = 0.5) -> torch.Tensor:

        self.model.eval()

        # Ensure input has shape (1, C, H, W)
        if image.ndim == 3:
            image = image.unsqueeze(0)

        image = image.to(self.device)

        with torch.no_grad():
            with autocast(enabled=self.mixed_precision):
                logits = self.model(image)

        # BINARY SEGMENTATION — 1 output channel
        if logits.size(1) == 1:
            probs = torch.sigmoid(logits)
            pred = (probs > threshold).float()
            return pred.squeeze().cpu()

        # MULTICLASS — output shape: (B, C, H, W)
        else:
            preds = torch.argmax(logits, dim=1)   # (B, H, W)
            return preds.squeeze().cpu()
