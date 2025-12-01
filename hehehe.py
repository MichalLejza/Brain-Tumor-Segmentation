import torch

from server.loggers.artifacts_logger import ArtifactsManager
from server.loggers.metrics_logger import MetricsLogger
from server.loggers.run_logger import start_run
from server.loggers.system_logger import SystemLogger
from server.loggers.weights_logger import WeightsLogger
from server.utils.utils import get_or_create_experiment
from server.utils.utils import load_mlflow_config


def mlflow_pipeline():

    # 1) Load config
    config = load_mlflow_config()

    # 2) Create TEST experiment
    experiment_id = get_or_create_experiment(config)
    print("[OK] Experiment ID =", experiment_id)

    # 3) Dummy model (mini linear layer)
    model = torch.nn.Linear(10, 2)

    # 4) Fake data for metrics
    epochs = 5
    train_loss_hist = []
    val_loss_hist = []
    train_dice_hist = []
    val_dice_hist = []

    # 5) Start a run
    with start_run(config, model_name="Testowy-RUN", experiment_id=experiment_id) as run:

        run_id = run.info.run_id
        print("[OK] Run ID =", run_id)

        metrics_logger = MetricsLogger(config)
        weights_manager = WeightsLogger(config, run_id)
        artifacts_manager = ArtifactsManager(config)
        system_logger = SystemLogger(config)

        # log system info
        system_logger.log_to_mlflow()

        # 6) Run through a few fake epochs
        for epoch in range(epochs):

            train_loss = 1.0 / (epoch + 1)
            val_loss = 1.2 / (epoch + 1)
            train_dice = 0.1 * epoch
            val_dice = 0.08 * epoch

            train_loss_hist.append(train_loss)
            val_loss_hist.append(val_loss)
            train_dice_hist.append(train_dice)
            val_dice_hist.append(val_dice)

            # log metrics
            metrics_logger.log_all(
                train_metrics={"loss": train_loss, "dice_score": train_dice},
                val_metrics={"loss": val_loss, "dice_score": val_dice},
                epoch=epoch
            )

            # log weights (fake)
            weights_manager.log_weights(
                model=model,
                epoch=epoch,
                metric_value=val_loss  # best metric logic
            )

        # Save learning curve plot
        artifacts_manager.log_learning_curve(
            epochs=list(range(epochs)),
            train_loss=train_loss_hist,
            val_loss=val_loss_hist,
            train_dice=train_dice_hist,
            val_dice=val_dice_hist,
        )


if __name__ == "__main__":
    mlflow_pipeline()
