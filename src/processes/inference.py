import os
import numpy as np
from src.dataset_handler.datahandler import DataHandler


class Inference:
    def __init__(self, model_path: str, datahandler: DataHandler = None):
        self.model_path = model_path
        self.datahandler = datahandler

    def