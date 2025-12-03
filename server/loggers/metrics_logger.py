import mlflow

from server.utils.config_loader import MLFlowConfig


class MetricsLogger:
    def __init__(self, config: MLFlowConfig):
        self.config = config
        self.train_metrics = set(config.metrics.train)
        self.val_metrics = set(config.metrics.val)
        self.frequency = config.metrics.frequency

    def _should_log(self, epoch: int) -> bool:
        return epoch % self.frequency == 0

    def log_train_metrics(self, metrics: dict, epoch: int):
        if not self.config.logging.log_metrics:
            return

        if not self._should_log(epoch):
            return

        for name, value in metrics.items():
            if name in self.train_metrics:
                mlflow.log_metric(f"train.{name}", value, step=epoch)

    def log_val_metrics(self, metrics: dict, epoch: int):
        if not self.config.logging.log_metrics:
            return

        if not self._should_log(epoch):
            return

        for name, value in metrics.items():
            if name in self.val_metrics:
                mlflow.log_metric(f"val.{name}", value, step=epoch)

    def log_all(self, train_metrics: dict, val_metrics: dict, epoch: int):
        self.log_train_metrics(train_metrics, epoch)
        self.log_val_metrics(val_metrics, epoch)
