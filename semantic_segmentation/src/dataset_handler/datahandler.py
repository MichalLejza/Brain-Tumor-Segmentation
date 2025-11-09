from torch.utils.data import DataLoader

from semantic_segmentation.src.utils.image_utils import *
from .dataset import MedicalDataset
from .dataset_indexer import DatasetIndexer
from .transforms import Transforms
import torch.multiprocessing as mp
mp.set_start_method('spawn', force=True)

class DataHandler:
    def __init__(self):
        self.dataset_config = load_dataset_config()
        self.indexer = DatasetIndexer()
        self.datasets = {}
        self.dataloaders = {}

        self._init_datasets_and_loaders()

    def _init_datasets_and_loaders(self):
        for split in ['train', 'val', 'test']:
            config = self.dataset_config.get('loader').get(split)
            samples = self.indexer.get_split(split)
            transform = Transforms(split=split)
            dataset = MedicalDataset(samples=samples, transform=transform)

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
        return self.dataloaders[split]
