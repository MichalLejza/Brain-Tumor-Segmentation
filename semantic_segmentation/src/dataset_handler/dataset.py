import torch
from torch.utils.data import Dataset
import SimpleITK as sitk
import numpy as np
from pathlib import Path
from typing import Callable, Tuple, Optional, List, Dict
from PIL import Image
from semantic_segmentation.src.utils.image_utils import get_all_file_types

from semantic_segmentation.src.dataset_handler.dataset_indexer import DatasetIndexer
from semantic_segmentation.src.dataset_handler.transforms import Transforms


class MedicalDataset(Dataset):
    """

    """

    def __init__(self, indexer: List[Dict[str, str]], transform: Transforms, type: str) -> None:
        self.indexer = indexer
        self.transform = transform
        self.type = type
        self.types: List[str] = get_all_file_types()

    def __len__(self) -> int:
        return len(self.indexer)

    def _load_image(self, path: str) -> Image.Image:
        pass

    def _load_mask(self, path: str) -> Image.Image:
        pass

    def __getitem__(self, idx: int) -> Tuple:
        img_path = self.indexer[idx][self.type]
        seg_path = self.indexer[idx]['seg']

        image = self._load_image(img_path)
        mask = self._load_mask(seg_path)

