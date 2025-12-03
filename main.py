from src.config_load.data_load import load_dataset_config
from src.config_load.model_load import load_model_config
from src.dataset_handler.datahandler import DataHandler
from src.training.builders import *
from src.training.trainer import Trainer


data_config = load_dataset_config()
model_config = load_model_config()

unet = build_model(model_config.model, model_config.activations)
loss_function = build_loss(model_config.loss)
optimizer = build_optimizer(unet, model_config.optimizer)
metrics = build_metrics(model_config.metrics)
scheduler = build_scheduler(optimizer, model_config.scheduler)
train_data_handler = DataHandler(data_config.processed_dirs, data_config.dataset_percent, data_config.train_loader, data_config.train_transforms, split='train')
val_data_handler = DataHandler(data_config.processed_dirs, data_config.dataset_percent, data_config.val_loader, data_config.val_transforms, split='val')

trainer = Trainer(
    model=unet,
    optimizer=optimizer,
    loss_function=loss_function,
    metrics=metrics,
    device='cuda',
    scheduler=scheduler,
)
trainer.fit(
    train_loader=train_data_handler.get_loader(),
    val_loader=val_data_handler.get_loader(),
    epochs=model_config.training.epochs
)