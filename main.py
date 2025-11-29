from src.model.training.builders import *
from src.model.training.trainer import Trainer
from src.utils.image_utils import load_dataset_config, load_model_config


if __name__ == '__main__':
    model_config = load_model_config()
    model = build_model(model_config.get("model"))
    loss = build_loss(model_config.get("loss"))
    optimizer = build_optimizer(model, model_config.get("optimizer"))
    metrics = build_metrics(model_config.get("metrics"))
    scheduler = build_scheduler(optimizer, model_config.get("scheduler"))
    data_handler = build_data_handler()

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_function=loss,
        metrics=metrics,
        device=model_config.get("device"),
        scheduler=scheduler,
    )

    trainer.fit(
        data_handler[0],
        data_handler[1],
        epochs=model_config.get("training").get("epochs"),
    )

