from typing import List, Dict, Optional
import pandas as pd
from pathlib import Path


class DatasetIndexer:
    """

    """

    def __init__(self):
        pass

    def open_config(self) -> None:
        pass

    def load_train_dataset(self) -> None:
        pass

    def load_test_dataset(self) -> None:
        pass

    def load_val_dataset(self) -> None:
        pass

    def build_index(self) -> None:
        pass

    def save_index(self, path: Path) -> None:
        pass

    def load_index(self, path: Path) -> None:
        pass

    def get_paths(self) -> Dict[str, List[Dict[str, Path]]]:
        pass
