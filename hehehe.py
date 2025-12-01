from src.utils.image_utils import load_model_config
from src.training.builders import *


if __name__ == '__main__':
    model_config = load_model_config()
    model = build_model(model_config.get("model"))
    print(model)