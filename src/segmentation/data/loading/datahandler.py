from torch.utils.data import DataLoader

from segmentation.config import DataLoaderConfig, DataPercentConfig, PathsConfig, TransformsConfig
from segmentation.data.loading.dataset_indexer import DatasetIndexer
from segmentation.data.loading.medical_dataset import MedicalDataset
from segmentation.data.transforms.pipeline import Transforms


class DataHandler:
    """
    High-level utility that wires together indexing, transforms, dataset, and DataLoader.

    This class:
      1) Selects the proper dataset directory based on the requested split ("train"/"val"/"test").
      2) Builds a DatasetIndexer to gather (image_path, mask_path_or_none) pairs.
      3) Creates a MedicalDataset and attaches a Transforms pipeline.
      4) Wraps the dataset in a PyTorch DataLoader using the provided loader configuration.

    It is designed to keep data-loading setup in one place and expose a ready-to-use DataLoader.
    """

    def __init__(
        self,
        paths: PathsConfig,
        percent: DataPercentConfig,
        loaders_config: DataLoaderConfig,
        transform_config: TransformsConfig,
        split: str,
    ) -> None:
        """
        Initialize the data pipeline for a given dataset split.

        :param paths: Object containing dataset directories (train/val/test).
        :param percent: Object specifying the fraction of data to use per split.
        :param loaders_config: DataLoader configuration (batch_size, workers, etc.).
        :param transform_config: Configuration for the transforms pipeline.
        :param split: Which split to build: "train", "val", or "test".
        """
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
        """
        Create a DatasetIndexer for the requested split.

        :param split: "train", "val", or "test".
        :param paths: Object containing dataset directories.
        :param percent: Object containing data usage fractions per split.
        :return: DatasetIndexer configured for the chosen split.
        :raises NotImplementedError: If split is not one of the supported values.
        """
        if split == "train":
            return DatasetIndexer(path=paths.train_dir, percent=percent.train)
        elif split == "val":
            return DatasetIndexer(path=paths.val_dir, percent=percent.val)
        elif split == "test":
            return DatasetIndexer(path=paths.test_dir, percent=percent.test)
        else:
            raise NotImplementedError(f"Unknown split {split}")

    @staticmethod
    def build_data_loader(loader_config: DataLoaderConfig, dataset: MedicalDataset) -> DataLoader:
        """
        Build a torch.utils.data.DataLoader using the provided configuration.

        :param loader_config: DataLoaderConfig with parameters like batch_size and num_workers.
        :param dataset: Dataset instance to wrap in a DataLoader.
        Worker-only options (``persistent_workers``, ``prefetch_factor``) are passed only when
        ``num_workers > 0``; PyTorch rejects them for single-process loading.

        :return: Configured DataLoader instance.
        """
        uses_workers: bool = loader_config.num_workers > 0
        return DataLoader(
            dataset=dataset,
            batch_size=loader_config.batch_size,
            num_workers=loader_config.num_workers,
            shuffle=loader_config.shuffle,
            pin_memory=loader_config.pin_memory,
            persistent_workers=loader_config.persistent_workers and uses_workers,
            prefetch_factor=loader_config.prefetch_factor if uses_workers else None,
            drop_last=loader_config.drop_last,
        )

    def get_loader(self) -> DataLoader:
        """
        Return the configured DataLoader.

        :return: PyTorch DataLoader instance for the selected split.
        """
        return self.data_loader

    def __repr__(self) -> str:
        """
        Return a readable summary of the handler configuration.

        Includes basic loader settings and also appends string representations
        of the transforms pipeline and indexer for quick debugging.

        :return: String representation of DataHandler.
        """
        return (
            "DataHandler(\n"
            f"\tsplit: {self.split}\n"
            f"\tNumber of batches: {len(self.data_loader)}\n"
            f"\tBatch size: {self.loaders_config.batch_size}\n"
            f"\tShuffle: {self.loaders_config.shuffle}\n"
            f"\tPin memory: {self.loaders_config.pin_memory}\n"
            f"\tPrefetch factor: {self.loaders_config.prefetch_factor}\n"
            f"\tDrop last: {self.loaders_config.drop_last}\n)\n"
            f"{self.transform}\n"
            f"{self.indexer}"
        )
