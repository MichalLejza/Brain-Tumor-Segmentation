import random
import numpy as np
import torch
from torchvision.transforms.v2 import functional as f, InterpolationMode
from src.utils.image_utils import load_dataset_config


class Resize:
    def __init__(self, height, width):
        self.size = [height, width]

    def __call__(self, img, mask):
        img = f.resize(img, self.size, interpolation=InterpolationMode.BILINEAR)
        mask = f.resize(mask, self.size, interpolation=InterpolationMode.NEAREST)
        return img, mask

class RandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img, mask):
        if random.random() < self.p:
            img = f.hflip(img)
            mask = f.hflip(mask)
        return img, mask

class RandomRotation:
    def __init__(self, degrees=0):
        self.degrees = degrees

    def __call__(self, img, mask):
        angle = random.uniform(-self.degrees, self.degrees)
        img = f.rotate(img, angle, interpolation=InterpolationMode.BILINEAR)
        mask = f.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)
        return img, mask

class ToTensor:
    def __call__(self, img, mask):
        if isinstance(img, np.ndarray):
            img = torch.from_numpy(img).float()
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask).long()

        return img, mask

class Normalize:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, img, mask):
        img = f.normalize(img, self.mean, self.std)
        return img, mask


class Transforms:
    def __init__(self, split: str = 'train'):
        dataset_config = load_dataset_config()
        transform_list = dataset_config.get('transform').get(split)
        self.transforms = []
        self.split = split

        for transform in transform_list:
            name = transform['name']
            if name == 'Resize':
                self.transforms.append(Resize(height=transform['height'], width=transform['width']))
            if name == 'ToTensor':
                self.transforms.append(ToTensor())
            elif name == 'RandomHorizontalFlip':
                p = transform.get('p', 0.5)
                self.transforms.append(RandomHorizontalFlip(p))
            elif name == 'RandomRotation':
                deg = transform.get('degrees', 0)
                self.transforms.append(RandomRotation(deg))
            elif name == 'Normalize':
                self.transforms.append(Normalize(mean=transform.get('mean'), std=transform.get('std')))

    def __call__(self, img, mask):
        for transform in self.transforms:
            img, mask = transform(img, mask)
        return img, mask
