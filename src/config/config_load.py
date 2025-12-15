import os
import yaml
from src.config.dataset_config import (
    PathsConfig,
    DataPercentConfig,
    TransformsConfig,
    DataLoaderConfig,
    DatasetConfig,
)
from src.config.model_config import (
    ModelConfig,
    ActivationConfig,
    LossConfig,
    OptimizerConfig,
    MetricConfig,
    SchedulerConfig,
    TrainingConfig,
    ProcessConfig
)

def validate_path(path: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(f"[ERROR] path: {path} does not exist")


def create_paths_config(config: dict, data_path: str) -> PathsConfig:
    return PathsConfig(
        raw_dir=os.path.join(data_path, config.get("raw_dir")),
        train_dir=os.path.join(data_path, config.get("train_dir")),
        test_dir=os.path.join(data_path, config.get("test_dir")),
        val_dir=os.path.join(data_path, config.get("val_dir")),
    )

def create_data_percent_config(config: dict) -> DataPercentConfig:
    return DataPercentConfig(
        train=float(config.get("train")),
        test=float(config.get("test")),
        val=float(config.get("val"))
    )

def create_transforms_config(config: list[dict]) -> TransformsConfig:
    for transform in config:
        if transform.get("name") == "Resize":
            transform["height"] = int(transform.get("height"))
            transform["width"] = int(transform.get("width"))
        elif transform.get("name") == "RandomHorizontalFlip":
            transform["p"] = float(transform.get("p"))
        elif transform.get("name") == "RandomVerticalFlip":
            transform["p"] = float(transform.get("p"))
        elif transform.get("name") == "Normalize":
            transform["p_min"] = float(transform.get("p_min"))
            transform["p_max"] = float(transform.get("p_max"))
            transform["eps"] = float(transform.get("eps"))
        elif transform.get("name") == "RandomRotation":
            transform["degrees"] = float(transform.get("degrees"))
        elif transform.get("name") == "GaussianNoise":
            transform["std"] = float(transform.get("std"))
            transform["mean"] = float(transform.get("mean"))
        elif transform.get("name") == "GaussianBlur":
            transform["sigma"] = float(transform.get("sigma"))
            transform["kernel_size"] = int(transform.get("kernel_size"))
        elif transform.get("name") == "BiasFieldAugmentation":
            transform["alpha"] = float(transform.get("alpha"))

    return TransformsConfig(config)


def create_data_loader_config(config: dict) -> DataLoaderConfig:
    return DataLoaderConfig(
        batch_size=int(config.get("batch_size")),
        shuffle=bool(config.get("shuffle")),
        num_workers=int(config.get("num_workers")),
        pin_memory=bool(config.get("pin_memory")),
        persistent_workers=bool(config.get("persistent_workers")),
        prefetch_factor=int(config.get("prefetch_factor")),
        drop_last=bool(config.get("drop_last")),
    )

def create_model_config(config: dict) -> ModelConfig:
    return ModelConfig(
        input_channels=int(config.get("input_channels")),
        output_classes=int(config.get("output_classes")),
        encoder_channels=config.get("encoder_channels"),
        middle_channels=config.get("middle_channels"),
        decoder_channels=config.get("decoder_channels"),
        initializer=config.get("initializer"),
        normalization=config.get("normalization"),
        dropout=config.get("dropout")
    )

def create_metrics_config() -> MetricConfig:
    pass

def create_activation_config() -> ActivationConfig:
    pass

def create_optimizer_config() -> OptimizerConfig:
    pass

def create_loss_config() -> LossConfig:
    pass

def create_scheduler_config() -> SchedulerConfig:
    pass

def create_training_config() -> TrainingConfig:
    pass



def load_dataset_config(config_path: str) -> 'DatasetConfig':
    with open(config_path, "r", encoding="utf-8") as f:
        content = yaml.safe_load(f)

    data_path = content.get('data_path')
    validate_path(data_path)

    data_config = DatasetConfig(
        raw_dirs=create_paths_config(config=content.get('raw_paths'), data_path=data_path),
        processed_dirs=create_paths_config(config=content.get('processed_paths'), data_path=data_path),
        sample_dirs=create_paths_config(config=content.get('sample_paths'), data_path=data_path),
        dataset_percent=DataPercentConfig(**content.get('dataset_percent')),
        train_transforms=TransformsConfig(content.get('train_transform')),
        val_transforms=TransformsConfig(content.get('val_transform')),
        test_transforms=TransformsConfig(content.get('test_transform')),
        train_loader=DataLoaderConfig(**content.get('loader').get('train')),
        val_loader=DataLoaderConfig(**content.get('loader').get('val')),
        test_loader=DataLoaderConfig(**content.get('loader').get('test')),
    )
    return data_config


def load_model_config(config_path: str) -> 'ProcessConfig':
    with open(config_path, "r", encoding="utf-8") as f:
        content = yaml.safe_load(f)

    return ProcessConfig(
        model=ModelConfig(**content.get('model')),
        activations=ActivationConfig(**content.get('activation')),
        loss=LossConfig(**content.get('loss')),
        metrics=MetricConfig(content.get('train_metrics')),
        val_metrics=MetricConfig(content.get('val_metrics')),
        optimizer=OptimizerConfig(**content.get('optimizer')),
        scheduler=SchedulerConfig(**content.get('scheduler')),
        training=TrainingConfig(**content.get('training'))
    )


if __name__ == '__main__':
    config = load_dataset_config('/home/michal/PycharmProjects/PracaInzynierska/config/dataset_config.yaml')
    print(config)