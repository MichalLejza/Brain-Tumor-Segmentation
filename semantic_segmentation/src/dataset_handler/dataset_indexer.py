import yaml
from pathlib import Path
from typing import Dict, List
import os


class DatasetIndexer:
    """

    """

    def __init__(self):
        """

        """
        self.config: Dict = self.open_config()
        self.train_dir = self.config["train_dir"]
        self.val_dir = self.config["val_dir"]
        self.test_dir = self.config["test_dir"]

        self.index: Dict[str, List] = {'train': self.build_split(dir_path=self.train_dir),
                                       'val': self.build_split(dir_path=self.val_dir),
                                       'test': self.build_split(dir_path=self.test_dir)}

    @staticmethod
    def open_config() -> Dict:
        """

        :return:
        """
        config_path = Path(__file__).parent.parent.parent / 'config' / 'dataset_config.yaml'
        if not config_path.exists():
            raise FileNotFoundError(config_path)
        with open(config_path, 'r') as stream:
            config = yaml.safe_load(stream)
        if 'data' not in config:
            raise ValueError(f"Config file does not contain a data section: {config}")
        return config['data']

    @staticmethod
    def __get_type(path: str) -> str:
        last_part: str = path.split('-')[-1]
        file_type: str = last_part.split('.')[0]
        return file_type

    def build_split(self, dir_path: str) -> List[Dict[str, str]]:
        """

        :param dir_path:
        :return:
        """
        paths: List[Dict[str, str]] = []

        for dirs in os.listdir(dir_path):
            patient_dir = os.path.join(dir_path, dirs)
            type_dirs: Dict[str, str] = {}
            for file in os.listdir(patient_dir):
                mode: str = self.__get_type(path=file)
                type_dirs[mode] = os.path.join(patient_dir, file)
            paths.append(type_dirs)
        return paths

    def get_paths(self, mode: str) -> List[Dict[str, Path]]:
        if mode not in self.index:
            raise KeyError(f"{mode} is not a valid mode")
        return self.index[mode]

    def summary(self) -> str:
        lines = ["[DatasetIndexer Summary]"]
        for mode, paths in self.index.items():
            lines.append(f" - {mode} files: {len(paths)}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


if __name__ == '__main__':
    dataset_indexer = DatasetIndexer()
    print(dataset_indexer)
