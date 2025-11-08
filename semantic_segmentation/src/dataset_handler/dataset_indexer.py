import yaml
from pathlib import Path
from typing import Dict, List, Tuple


class DatasetIndexer:
    """

    """

    def __init__(self):
        pass

    @staticmethod
    def open_config() -> dict:
        config_path = Path(__file__).parent.parent.parent / 'config' / 'dataset_config.yaml'
        if not config_path.exists():
            raise FileNotFoundError(config_path)
        with open(config_path, 'r') as stream:
            config = yaml.safe_load(stream)
        if 'data' not in config:
            raise ValueError(f"Config file does not contain a data section: {config}")
        return config

    def load_train_dataset(self) -> None:
        pass

    def load_test_dataset(self) -> None:
        pass

    def load_val_dataset(self) -> None:
        pass

    def build_index(self) -> None:
        pass

    def get_paths(self, mode: str) -> List[Dict[str, Path]]:
        pass

    def summary(self) -> str:
        pass

    def __repr__(self) -> str:
        return self.summary()
