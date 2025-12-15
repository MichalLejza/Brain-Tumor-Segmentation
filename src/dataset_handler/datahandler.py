from torch.utils.data import DataLoader

from src.dataset_handler.dataset import MedicalDataset
from src.dataset_handler.dataset_indexer import DatasetIndexer
from src.dataset_handler.transforms import Transforms
from src.config.dataset_config import *

class DataHandler:
    """

    """
    def __init__(self, paths: PathsConfig, percent: DataPercentConfig, loaders_config: DataLoaderConfig,
                 transform_config: TransformsConfig, split: str):
        self.paths: PathsConfig = paths
        self.percent: DataPercentConfig = percent
        self.loaders_config: DataLoaderConfig = loaders_config
        self.split: str = split
        self.transform_config: TransformsConfig = transform_config

        self.transform: Transforms = Transforms(transform_config=transform_config)
        self.indexer: DatasetIndexer = self.build_indexer(split, paths, percent)
        self.dataset: MedicalDataset = MedicalDataset(self.indexer.get_split(), self.transform)
        self.data_loader: DataLoader = self.build_data_loader(self.loaders_config, self.dataset)

    def build_indexer(self, split: str, paths: PathsConfig, percent: DataPercentConfig) -> DatasetIndexer:
        if split == "train":
            return DatasetIndexer(path=paths.train_dir, percent=percent.train)
        elif split == "val":
            return DatasetIndexer(path=paths.val_dir, percent=percent.val)
        elif split == "test":
            return DatasetIndexer(path=paths.test_dir, percent=percent.test)
        else:
            raise NotImplementedError(f"Unknown split {split}")

    @staticmethod
    def build_data_loader(loader_config, dataset: MedicalDataset) -> DataLoader:
        return DataLoader(
            dataset=dataset,
            batch_size=loader_config.batch_size,
            num_workers=loader_config.num_workers,
            shuffle=loader_config.shuffle,
            pin_memory=loader_config.pin_memory,
            persistent_workers=loader_config.persistent_workers,
            prefetch_factor=loader_config.prefetch_factor,
            drop_last=loader_config.drop_last,
        )

    def get_loader(self) -> DataLoader:
        return self.data_loader

    def __repr__(self):
        lines = ("DataHandler(\n"
                 f"\tsplit: {self.split}\n"
                 f"\tNumber of batches: {len(self.data_loader)}\n"
                 f"\tBatch size: {self.loaders_config.batch_size}\n"
                 f"\tShuffle: {self.loaders_config.shuffle}\n"
                 f"\tPin memory: {self.loaders_config.pin_memory}\n"
                 f"\tPrefetch factor: {self.loaders_config.prefetch_factor}\n"
                 f"\tDrop last: {self.loaders_config.drop_last}\n)\n"
                 f"{self.transform}"
                 f"{self.indexer}"
                 )
        return lines
