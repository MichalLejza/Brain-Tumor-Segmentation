from torch.utils.data import DataLoader

from src.dataset_handler.dataset import MedicalDataset
from src.dataset_handler.dataset_indexer import DatasetIndexer
from src.dataset_handler.transforms import Transforms
from src.utils.image_utils import load_dataset_config


class DataHandler:
    """

    """
    def __init__(self):
        self.dataset_config: dict = load_dataset_config()
        self.indexer: DatasetIndexer = DatasetIndexer()
        self.datasets: dict[str, MedicalDataset] = dict()
        self.dataloaders: dict[str, DataLoader] = dict()

        self._init_datasets_and_loaders()

    def _init_datasets_and_loaders(self):
        """

        :return:
        """
        for split in ['train', 'val', 'test']:
            config: dict = self.dataset_config.get('loader').get(split)
            samples: list[tuple[str, str | None]] = self.indexer.get_split(split)
            transform: Transforms = Transforms(split=split)
            dataset: MedicalDataset = MedicalDataset(samples=samples, transform=transform)

            loader = DataLoader(
                dataset=dataset,
                batch_size=config.get('batch_size'),
                num_workers=config.get('num_workers'),
                shuffle=config.get('shuffle'),
                pin_memory=config.get('pin_memory'),
                persistent_workers=config.get('persistent_workers'),
                prefetch_factor=config.get('prefetch_factor'),
                drop_last=config.get('drop_last'),
            )

            self.datasets[split] = dataset
            self.dataloaders[split] = loader

    def get_loader(self, split: str) -> DataLoader:
        """

        :param split:
        :return:
        """
        return self.dataloaders[split]
