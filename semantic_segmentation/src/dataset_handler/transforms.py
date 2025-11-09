import random
from typing import Dict, List

import yaml
from pathlib import Path
import torchvision.transforms.functional as F
from PIL import Image
from torch import nn
import torchvision.transforms as t


class Transforms(nn.Module):
    """
    Klasa budująca customowy pipeline transformacji na podstawie pliku 'dataset_config.yaml'
    Działa analogicznie do torchvision.transforms.Compose, tylko że mamy pełną kontrolę z pliku YAML
    """

    def __init__(self, mode: str = 'train'):
        """
        Inicjalizuje pipeline transformacji

        :param mode: tryb transformacji, albo dla trybu treningowego albo walidacyjnego
        """
        super().__init__()
        self.mode = mode
        self.transforms: list = []

        try:
            self.config = self.load_config(mode)
        except FileNotFoundError:
            print(f"Config file not found: {self.config}")
        except ValueError:
            print(f"Config file invalid: {self.config}")

        self.transforms = self._parse_transform()

        if self.transforms.__len__() == 0:
            print(f"[WARNING] No active transforms found for split '{mode}'.")

        self.pipeline: t.Compose = t.Compose(self.transforms)

    @staticmethod
    def load_config(mode: str) -> dict:
        """
        Funkcja służąca do otworzenia pliku 'dataset_config.yaml' i obsłużeniu ewentualnych wyjątków
        :param mode: tryb transformacji
        :return: słownik z transformacjami
        """
        config_path = Path(__file__).parent.parent.parent / 'config' / 'dataset_config.yaml'
        if not config_path.exists():
            raise FileNotFoundError(config_path)
        with open(config_path, 'r') as stream:
            config = yaml.safe_load(stream)
        if 'transform' not in config:
            raise ValueError(f"Config file does not contain a transform: {config}")
        if mode not in config['transform']:
            raise ValueError(f"Config file does not contain required mode: {config['transform']}")

        transform_config = config['transform'][mode]
        if not isinstance(transform_config, dict):
            raise ValueError(f"Transform section for '{mode}' must be a dictionary.")
        return transform_config

    @staticmethod
    def _parse_transform(params: dict) -> List:
        """


        :param name: Nazwa transformacji
        :param params: Słownik z transformacjami z pliku YAML
        :return: Obiekt transfomracji
        """

        for name, params in params.items():
            if not params.get('enabled', False):
                continue
            self

    def __call__(self, sample: Dict[str, Image.Image]) -> Dict:
        """

        :param sample:
        :return:
        """
        image, mask = sample['image'], sample['mask']

        for name, params in self.config.items():
            apply_to_mask = params.get('apply_to_mask', True)

            if name == "RandomHorizontalFlip":
                if random.random() < params.get("p", 0.5):
                    image = F.hflip(image)
                    if apply_to_mask:
                        mask = F.hflip(mask)

            elif name == "RandomVerticalFlip":
                if random.random() < params.get("p", 0.5):
                    image = F.vflip(image)
                    if apply_to_mask:
                        mask = F.vflip(mask)

            elif name == "RandomRotation":
                angle = random.uniform(-params.get("degrees", 30), params.get("degrees", 30))
                image = F.rotate(image, angle)
                if apply_to_mask:
                    mask = F.rotate(mask, angle)

            elif name == "ColorJitter":
                jitter = t.ColorJitter(
                    brightness=params.get("brightness", 0),
                    contrast=params.get("contrast", 0),
                    saturation=params.get("saturation", 0),
                    hue=params.get("hue", 0)
                )
                image = jitter(image)

            elif name == "Normalize":
                image = F.normalize(
                    image,
                    mean=params.get("mean", [0.5]),
                    std=params.get("std", [0.5])
                )

    def summary(self) -> str:
        """

        :return:
        """
        lines = ["[Transform Pipeline]"]
        for transform in self.transforms:
            lines.append(f" - {transform}")
        return "\n".join(lines)

    def __repr__(self):
        """

        :return:
        """
        return self.summary()
