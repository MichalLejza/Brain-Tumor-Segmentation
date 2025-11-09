import torch
from torch.utils.data import DataLoader

from semantic_segmentation.src.utils.image_utils import *
from .dataset import MedicalDataset
from .dataset_indexer import DatasetIndexer
from .transforms import Transforms


class DataHandler:
    def __init__(self):
        self.dataset_config = load_dataset_config()
        self.batch_size = self.dataset_config.get('loader').get('batch_size')
        self.num_workers = self.dataset_config.get('loader').get('num_workers')
        self.device = self.dataset_config.get('loader').get('device')
        self.shuffle = self.dataset_config.get('loader').get('shuffle')

        self.indexer = DatasetIndexer()
        self.datasets = {}
        self.dataloaders = {}

        self._init_datasets_and_loaders()

    def _init_datasets_and_loaders(self):
        for split in ['train', 'val', 'test']:
            samples = self.indexer.get_split(split)
            transform = Transforms(split=split)
            dataset = MedicalDataset(samples=samples, transform=transform, device=self.device)

            loader = DataLoader(
                dataset=dataset,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                shuffle=(split == 'training'),
                pin_memory=(self.device == 'cuda'),
            )

            self.datasets[split] = dataset
            self.dataloaders[split] = loader

    def get_loader(self, split: str) -> DataLoader:
        return self.dataloaders[split]

