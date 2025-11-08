import yaml
from pathlib import Path
from torch import nn
import torchvision.transforms as t


class Transforms(nn.Module):
    """

    """

    def __init__(self, mode: str = 'train'):
        """

        :param mode:
        """
        super().__init__()
        self.mode = mode

        try:
            self.config = self.load_config()
        except FileNotFoundError:
            print(f"Config file not found: {self.config}")

        if 'transform' not in self.config:
            raise ValueError(f"Config file does not contain a transform: {self.config}")
        if mode not in self.config['transform']:
            raise ValueError(f"Config file does not contain required mode: {self.config['transform']}")

        transform_config = self.config['transform'][mode]
        if not isinstance(transform_config, dict):
            raise ValueError(f"Transform section for '{mode}' must be a dictionary.")

        self.transforms: list = []
        for name, params in transform_config.items():
            enabled = params.get('enabled', False)
            if not enabled:
                continue
            transform = self._parse_transform(name, params)
            self.transforms.append(transform)

        if self.transforms.__len__() == 0:
            print(f"[WARNING] No active transforms found for split '{mode}'.")

        self.pipeline: t.Compose = t.Compose(self.transforms)

    @staticmethod
    def load_config() -> dict:
        """

        :return:
        """
        config_path = Path(__file__).parent.parent.parent / 'config' / 'dataset_config.yaml'
        if not config_path.exists():
            raise FileNotFoundError(config_path)
        with open(config_path, 'r') as stream:
            config = yaml.safe_load(stream)
        return config

    @staticmethod
    def _parse_transform(name: str, params: dict):
        """

        :param name:
        :param params:
        :return:
        """

        name = name.strip()
        if name == "ToTensor":
            return t.ToTensor()
        elif name == 'Normalize':
            return t.Normalize(
                mean=params.get("mean", [0.0]),
                std=params.get("std", [1.0])
            )
        elif name == "Resize":
            return t.Resize(size=params.get("size", [256, 256]))
        elif name == "RandomCrop":
            return t.RandomCrop(size=params.get("size", [128, 128]))
        elif name == "CenterCrop":
            return t.CenterCrop(size=params.get("size", [128, 128]))
        elif name == "RandomHorizontalFlip":
            return t.RandomHorizontalFlip(p=params.get("p", 0.5))
        elif name == "RandomVerticalFlip":
            return t.RandomVerticalFlip(p=params.get("p", 0.5))
        elif name == "ColorJitter":
            return t.ColorJitter(
                brightness=params.get("brightness", 0.0),
                contrast=params.get("contrast", 0.0),
                saturation=params.get("saturation", 0.0),
                hue=params.get("hue", 0.0)
            )
        else:
            raise ValueError(f"Unknown transform: {name}")

    def __call__(self, sample):
        """

        :param sample:
        :return:
        """
        return self.pipeline(sample)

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


if __name__ == '__main__':
    transforms = Transforms(mode='train')
    print(transforms)
