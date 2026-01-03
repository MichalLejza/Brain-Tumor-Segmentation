from src.config.config_load import load_model_config, load_dataset_config
from src.dataset_handler.datahandler import DataHandler
from src.processes.builders import *
from src.processes.train import *


if __name__ == '__main__':
    data_config = load_dataset_config("/home/michal/PycharmProjects/PracaInzynierska/config/dataset_config.yaml")
    model_config = load_model_config("/home/michal/PycharmProjects/PracaInzynierska/config/model_config.yaml")

    unet = build_model(model_config.model, model_config.activations)

    loss_function = build_loss(model_config.loss)

    optimizer = build_optimizer(unet, model_config.optimizer)

    train_metrics = build_metrics(model_config.metrics)

    val_metrics = build_metrics(model_config.val_metrics)

    train_data_handler = DataHandler(data_config.processed_dirs, data_config.dataset_percent, data_config.train_loader,
                                     data_config.train_transforms, split='train')

    val_data_handler = DataHandler(data_config.processed_dirs, data_config.dataset_percent, data_config.val_loader,
                                   data_config.val_transforms, split='val')

    scheduler = build_scheduler(optimizer=optimizer, scheduler_config=model_config.scheduler,
                                epochs=model_config.training.epochs, steps_per_epoch=len(train_data_handler.get_loader()))

    resume_fit(model=unet, optimizer=optimizer, loss_function=loss_function, train_metrics=train_metrics, val_metrics=val_metrics,
        device='cuda', train_loader=train_data_handler.get_loader(), val_loader=val_data_handler.get_loader(),
        epochs=50, scheduler=scheduler,
        mixed_precision=True,
        start_epoch=1,
        experiment_name='U-NET-10',
        experiments_path='/home/michal/PycharmProjects/PracaInzynierska/data'
    )