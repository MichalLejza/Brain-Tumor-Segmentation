import random
from typing import Tuple, Optional
from pathlib import Path
from src.utils.image_utils import load_dataset_config


class DatasetIndexer:
    """

    """
    def __init__(self):
        self.dataset_config: dict = load_dataset_config()
        self.train_path: Path = Path(self.dataset_config['data']['processed']['train_dir'])
        self.test_path: Path = Path(self.dataset_config['data']['processed']['test_dir'])
        self.val_path: Path = Path(self.dataset_config['data']['processed']['val_dir'])

        self.train_percent = self.dataset_config["dataset_percent"]["train"]
        self.val_percent = self.dataset_config["dataset_percent"]["val"]
        self.test_percent = self.dataset_config["dataset_percent"]["test"]

        self.index = {
            "train": self._build_split(self.train_path, self.train_percent),
            "val": self._build_split(self.val_path, self.val_percent),
            "test": self._build_split(self.test_path, self.test_percent),
        }

    @staticmethod
    def _build_split(split_path: Path, load_fraction: float=1.0, seed: int=42) -> list[Tuple[str, Optional[str]]]:
        """

        :param split_path:
        :return:
        :raises: FileNotFoundError:
        """
        if not split_path.exists():
            raise FileNotFoundError(f"Split path not found: {split_path}")

        indexed: list[Tuple[str, Optional[str]]] = []

        for patient_path in sorted(split_path.iterdir()):
            if not patient_path.is_dir():
                continue
            image_files = sorted(patient_path.glob('slice_*.npy'))
            mask_files = sorted(patient_path.glob('mask_*.npy'))

            mask_map = {m.stem.replace('mask_', ''): m for m in mask_files}

            for image_file in image_files:
                slice_id = image_file.stem.replace('slice_', '')
                mask = mask_map.get(slice_id, None)
                indexed.append((str(image_file), str(mask) if mask else None))

        if load_fraction < 1.0:
            random.seed(seed)

            total = len(indexed)
            target_size = max(1, int(total * load_fraction))
            indexed = random.sample(indexed, target_size)

        return indexed

    def get_split(self, split: str) -> list[Tuple[str, Optional[str]]]:
        """

        :param split:
        :return:
        :raises: FileNotFoundError:
        """
        if split not in self.index:
            raise ValueError(f"Invalid split '{split}'. Must be one of: {list(self.index.keys())}")
        return self.index[split]

    def __repr__(self) -> str:
        """

        :return:
        """
        lines = ["[DatasetIndexer Summary]"]
        for mode, paths in self.index.items():
            lines.append(f" - {mode} files: {len(paths)}")
        return "\n".join(lines)
