import mlflow
from server.utils.config_loader import MLFlowConfig
from server.utils.utils import format_run_name


class RunLogger:
    def __init__(self, config: MLFlowConfig, model_name: str, experiment_id: str):
        self.config = config
        self.model_name = model_name
        self.experiment_id = experiment_id
        self.run = None

    def __enter__(self):
        if self.config.run.auto_name:
            run_name = format_run_name(self.config.run.name_format, self.model_name)
        else:
            run_name = None

        self.run = mlflow.start_run(experiment_id=self.experiment_id, run_name=run_name)

        for key, value in self.config.run.add_tags.items():
            mlflow.set_tag(key, value)

        mlflow.set_tag("model_name", self.model_name)
        return self.run

    def __exit__(self, exc_type, exc_value, traceback):
        mlflow.end_run()
        if exc_type:
            print(f"[WARNING] Run ended with an exception: {exc_type.__name__}")


def start_run(config: MLFlowConfig, model_name: str, experiment_id: str):
    return RunLogger(config, model_name, experiment_id)
