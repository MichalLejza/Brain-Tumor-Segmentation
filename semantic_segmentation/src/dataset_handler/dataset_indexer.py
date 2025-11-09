from typing import Tuple, Optional
import sys

from semantic_segmentation.src.utils.image_utils import *


class DatasetIndexer:

    def __init__(self):
        self.dataset_config: Dict = load_dataset_config()
        self.train_path: Path = Path(self.dataset_config['data']['processed']['train_dir'])
        self.test_path: Path = Path(self.dataset_config['data']['processed']['test_dir'])
        self.val_path: Path = Path(self.dataset_config['data']['processed']['val_dir'])

        self.index = {
            "training": self._build_split(self.train_path),
            "validation": self._build_split(self.val_path),
            "testing": self._build_split(self.test_path),
        }

    @staticmethod
    def _build_split(split_path: Path) -> List[Tuple[str, Optional[str]]]:
        if not split_path.exists():
            raise FileNotFoundError(f"Split path not found: {split_path}")

        indexed: List[Tuple[str, Optional[str]]] = []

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

        return indexed

    def get_split(self, split: str) -> List[Tuple[str, Optional[str]]]:
        if split not in self.index:
            raise ValueError(f"Invalid split '{split}'. Must be one of: {list(self.index.keys())}")
        return self.index[split]

    def summary(self) -> str:
        lines = ["[DatasetIndexer Summary]"]
        for mode, paths in self.index.items():
            lines.append(f" - {mode} files: {len(paths)}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


if __name__ == '__main__':
    indexer = DatasetIndexer()
    print(indexer)
    split = indexer.get_split("training")
    print(split[2980])
    mask = np.load(split[2980][1])
    print(mask.shape)
    np.set_printoptions(threshold=sys.maxsize)
    print(mask)