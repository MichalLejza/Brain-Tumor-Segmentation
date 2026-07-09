import random
import numpy as np
import torch
import torch.nn.functional as nnF
import torchvision.transforms.functional as F

from torchvision.transforms.v2 import functional as f, InterpolationMode
from src.core.config import TransformsConfig


class GaussianNoise:
    def __init__(self, mean: float = 0.0, std: float = 0.05, p: float = 0.5):
        """
        Additive Gaussian noise applied only to the image tensor. Mask is unchanged.

        :param mean: Mean of the Gaussian noise.
        :param std:  Standard deviation of the noise.
        :param p: Probability of adding noise.
        """
        self.mean: float = mean
        self.std: float = std
        self.p: float = p

    def __call__(self, img: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        :param img: Image tensor or shape (C, H, W)
        :param mask: Segmentation mask tensor of shape (1, H, W), can be None
        :return: tuple(changed_img, mask)
        """
        if random.random() < self.p:
            noise: torch.Tensor = torch.randn_like(img) * self.std + self.mean
            img_noisy: torch.Tensor = img + noise
            return img_noisy, mask
        return img, mask

    def __repr__(self) -> str:
        """
        String representation of Transform.
        :return:
        """
        return f"GaussianNoise(mean={self.mean}, std={self.std})"


class GaussianBlur:
    def __init__(self, kernel_size: int = 5, sigma: float = 1.0, p: float = 0.5):
        """
        Apply Gaussian blur to the image tensor. Mask is unchanged.

        :param kernel_size: Size of the Gaussian kernel (odd number).
        :param sigma: Standard deviation of the Gaussian.
        :param p: Probability of adding blur.
        """
        self.kernel_size: list[int] = [kernel_size, kernel_size]
        self.sigma: list[float] = [sigma, sigma]
        self.p: float = p

    def __call__(self, img: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        :param img: Image tensor of shape (C, H, W)
        :param mask: Segmentation mask tensor of shape (1, H, W), can be None
        :return: tuple (changed_img, mask)
        """
        if random.random() < self.p:
            blurred: torch.Tensor = F.gaussian_blur(img, kernel_size=self.kernel_size, sigma=self.sigma)
            return blurred, mask
        return img, mask

    def __repr__(self) -> str:
        """
        String representation of Transform.
        """
        return f"GaussianBlur(kernel_size={self.kernel_size}, sigma={self.sigma})"


class GammaCorrection:
    def __init__(self, gamma_range=None, p: float = 0.5):
        """
        Non-linear intensity transformation: img_out = img ** gamma.
        Operates on normalized images.

        :param gamma_range: Range from which gamma is sampled.
        :param p: Probability of adding correction.
        """
        if gamma_range is None:
            gamma_range = [0.7, 1.5]
        self.gamma_range: list[float] = gamma_range
        self.p: float = p

    def __call__(self, img: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        :param img: Image tensor of shape (C, H, W)
        :param mask: Segmentation mask tensor of shape (1, H, W), can be None
        :return: tuple(changed_img, mask)
        """
        if random.random() < self.p:
            gamma: float = torch.empty(1).uniform_(*self.gamma_range).item()
            img_min: torch.Tensor = img.min()
            img_max: torch.Tensor = img.max()

            if img_max - img_min < 1e-8:
                return img, mask

            img_norm: torch.Tensor = (img - img_min) / (img_max - img_min)
            img_gamma: torch.Tensor = img_norm ** gamma
            img_out: torch.Tensor = img_gamma * (img_max - img_min) + img_min
            return img_out, mask

        return img, mask

    def __repr__(self) -> str:
        """
        String representation of Transform.
        """
        return f"GammaCorrection(gamma_range={self.gamma_range})"


class BiasFieldAugmentation:
    def __init__(self, alpha: float = 0.5, p: float = 0.5):
        """
        Apply smooth multiplicative bias field: img *= field

        :param alpha: Strength of the bias field.
        :param p: Probability of adding bias field.
        """
        self.alpha: float = alpha
        self.p: float = p

    def __call__(self, img: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        :param img: Image tensor of shape (C, H, W)
        :param mask: Segmentation mask tensor of shape (1, H, W), can be None
        :return:
        """

        if random.random() < self.p:
            modalities, height, width = img.shape
            field: torch.Tensor = torch.randn(modalities, height // 32, width // 32, device=img.device)
            field = nnF.interpolate(field.unsqueeze(1), size=(height, width), mode='bilinear', align_corners=False)
            field = field.squeeze(1)
            field = torch.exp(self.alpha * field)
            img_aug: torch.Tensor = img * field
            return img_aug, mask

        return img, mask

    def __repr__(self) -> str:
        """
        String representation of Transform.
        """
        return f"BiasFieldAugmentation(alpha={self.alpha})"


class Resize:
    def __init__(self, height: int, width: int):
        """
        Resize the image and mask to a fixed spatial resolution.

        - The image is resized using bilinear interpolation.
        - The mask is resized using nearest-neighbor interpolation.

        :param height: Target height of the output image/mask.
        :param width: Target width of the output image/mask.
        """
        self.size: list[int] = [height, width]

    def __call__(self, image: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Resizes both image and mask tensors. Or just Image if mask is not provided.

        :param image: Input image tensor of shape (C, H, W).
        :param mask: Segmentation mask tensor of shape (1, H, W).
        :return: tuple(resized_image, resized_mask) | tuple(resized_image, None)
        """
        # Bilinear interpolation for slice (image)
        image: torch.Tensor = f.resize(image, self.size, interpolation=InterpolationMode.BILINEAR)

        # Nearest-neighbor interpolation for mask
        if mask is not None:
            mask: torch.Tensor = f.resize(mask, self.size, interpolation=InterpolationMode.NEAREST)

        return image, mask

    def __repr__(self) -> str:
        """
        String representation of Transform.
        """
        return f"Resize(height={self.size[0]}, width={self.size[1]})"


class RandomVerticalFlip:
    def __init__(self, probability: float = 0.1):
        """
        Randomly flip the image and mask vertically (top–bottom) with a given probability.

        :param probability: Probability of applying the vertical flip.
        """
        self.probability: float = probability

    def __call__(self, image: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Apply a vertical flip to both image and mask.

        :param image: Image tensor of shape (C, H, W).
        :param mask: Segmentation mask tensor of shape (1, H, W).
        :return: tuple(flipped or original image, flipped or original mask) | tuple(flipped or original image, None)
        """
        # Apply flip based on probability
        if random.random() < self.probability:
            image: torch.Tensor = f.vflip(image)
            if mask is not None:
                mask: torch.Tensor = f.vflip(mask)

        return image, mask

    def __repr__(self) -> str:
        """
        String representation of Transform.
        """
        return f"RandomVerticalFlip(probability={self.probability})"


class RandomHorizontalFlip:
    def __init__(self, probability: float = 0.5):
        """
        Randomly flip the image and mask horizontally (left–right) with a given probability.

        :param probability: Probability of applying the horizontal flip.
        """
        self.probability: float = probability

    def __call__(self, image: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Apply a horizontal flip to both image and mask.

        :param image:  Image tensor of shape (C, H, W).
        :param mask: Segmentation mask tensor of shape (1, H, W).
        :return: tuple(flipped or original image, flipped or original mask) | tuple(flipped or original image, None)
        """
        # Apply flip based on probability
        if random.random() < self.probability:
            image: torch.Tensor = f.hflip(image)
            if mask is not None:
                mask: torch.Tensor = f.hflip(mask)

        return image, mask

    def __repr__(self):
        """
        String representation of Transform.
        """
        return f"RandomHorizontalFlip(probability={self.probability})"


class RandomRotation:
    def __init__(self, degrees: int = 0):
        """
        Randomly rotate the image and mask within a specified degree range.
        The rotation angle is sampled uniformly from: [-degrees, +degrees]

        Image:
        - rotated using bilinear interpolation (smooth for MRI intensities)
        Mask:
        - rotated using nearest-neighbor interpolation (preserves class labels)

        :param degrees: Maximum absolute rotation angle in degrees.
        """
        self.degrees: int = degrees

    def __call__(self, img: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Apply a random rotation to both image and mask.

        :param img:  Image tensor of shape (C, H, W).
        :param mask: Mask tensor of shape (1, H, W).
        :return: tuple(rotated image, rotated mask) | tuple(rotated image, None)
        """
        # Sample a random angle from the uniform range [-degrees, degrees]
        angle: float = random.uniform(-self.degrees, self.degrees)

        # Rotate image with bilinear interpolation (smooth values)
        img: torch.Tensor = f.rotate(img, angle, interpolation=InterpolationMode.BILINEAR)

        # Rotate mask with nearest interpolation (preserves labels)
        if mask is not None:
            mask: torch.Tensor = f.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)

        return img, mask

    def __repr__(self) -> str:
        """
        String representation of Transform.
        """
        return f"RandomRotation(degrees={self.degrees})"


class ToTensor:
    def __call__(self, img: np.ndarray, mask: np.ndarray | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Convert numpy arrays representing an MRI image and mask into PyTorch tensors.

        - The image is converted to float32 (required by most models and transforms).
        - The mask is converted to int64 (PyTorch expects class indices in long type).

        :param img: Input image as numpy array, shape (C, H, W).
        :param mask: Segmentation mask as numpy array, shape (H, W).
        :return: tuple(tensor_image, tensor_mask) | tuple(tensor_image, None)
        """
        # Convert image to float32 tensor
        if isinstance(img, np.ndarray):
            img: torch.Tensor = torch.from_numpy(img).float()

        # Convert mask to long tensor (class labels)
        if mask is not None:
            if isinstance(mask, np.ndarray):
                mask: torch.Tensor = torch.from_numpy(mask).long()

        return img, mask

    def __repr__(self) -> str:
        """
        String representation of Transform.
        """
        return "ToTensor(Numpy -> PyTorch Tensor)"


class Normalize:
    def __init__(self, percentile_min: float = 0.5, percentile_max: float = 99.5, epsilon: float = 1e-8):
        """
        Intensity normalization with percentile clipping and Z-score scaling.

        This transform performs the following steps per channel:
          1) Select non-zero voxels (ignoring background).
          2) Compute lower and upper percentiles on non-zero voxels.
          3) Clip all values to the computed range.
          4) Compute mean/std on non-zero voxels and apply Z-score normalization.

        :param percentile_min: Lower percentile for clipping.
        :param percentile_max: Upper percentile for clipping.
        :param epsilon:  Minimum allowed std to avoid division by zero.
        """
        self.percentile_min: float = percentile_min
        self.percentile_max: float = percentile_max
        self.epsilon: float = epsilon

    def __call__(self, img: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Apply percentile clipping and Z-score normalization to each modality.

        :param img: Tensor of shape (C, H, W), MRI modalities.
        :param mask: Segmentation mask (returned unchanged).
        :return: tuple(normalized image, mask) | tuple(normalized image, None)
        """
        img: torch.Tensor = img.float()
        modalities, height, width = img.shape

        # Output tensor (same shape and dtype)
        output_tensor: torch.Tensor = torch.zeros_like(img)

        for modality in range(modalities):
            channel: torch.Tensor = img[modality]

            # Select non-zero voxels
            non_zero_voxels: torch.Tensor = channel[channel > 0]

            # If the channel contains no foreground voxels, skip normalization
            if non_zero_voxels.numel() == 0:
                output_tensor[modality] = channel
                continue

            # Compute percentiles only on non-zero voxels
            lower: torch.Tensor = torch.quantile(non_zero_voxels, self.percentile_min / 100)
            upper: torch.Tensor = torch.quantile(non_zero_voxels, self.percentile_max / 100)

            # Apply percentile clipping
            channel: torch.Tensor = torch.clamp(channel, lower, upper)

            # Recompute non-zero mask after clipping
            non_zero_voxels: torch.Tensor = channel[channel > 0]

            # Compute statistics on foreground only
            mean: torch.Tensor = non_zero_voxels.mean()
            std: torch.Tensor = non_zero_voxels.std()

            # Avoid division by zero
            if std < self.epsilon:
                std = torch.tensor(self.epsilon, dtype=torch.float)

            # Z-score normalization
            channel: torch.Tensor = (channel - mean) / std
            output_tensor[modality] = channel

        return output_tensor, mask  # mask is returned unchanged

    def __repr__(self) -> str:
        """
        String representation of Transform.
        """
        return f"Normalize(p_min={self.percentile_min}, p_max={self.percentile_max})"


class Transforms:
    """
    Wrapper for applying a sequence of preprocessing and augmentation transforms.

    This class parses a configuration object (TransformsList) and constructs
    a list of transforms. During __call__, each transform is applied
    sequentially to both the image and mask.

    Supported transforms:
      - Resize
      - ToTensor
      - RandomHorizontalFlip
      - RandomRotation
      - Normalize
    """

    def __init__(self, transform_config: TransformsConfig):
        """
        Initialize the transform pipeline from the config.

        :param transform_config: A TransformsList object containing a list of transform with parameters.
        """

        self.transforms: list = []

        for transform in transform_config.transforms:
            name = transform.get("name")

            if name == "Resize":
                self.transforms.append(Resize(height=transform["height"], width=transform["width"]))
            elif name == "ToTensor":
                self.transforms.append(ToTensor())
            elif name == "RandomVerticalFlip":
                self.transforms.append(RandomVerticalFlip(probability=transform.get('probability', 0.5)))
            elif name == "RandomHorizontalFlip":
                probability: float = transform.get("probability", 0.5)
                self.transforms.append(RandomHorizontalFlip(probability=probability))
            elif name == "RandomRotation":
                degrees: int = transform.get("degrees", 0)
                self.transforms.append(RandomRotation(degrees=degrees))
            elif name == "Normalize":
                p_min: float = transform.get("p_min", 0.5)
                p_max: float = transform.get("p_max", 99.5)
                eps: float = float(transform.get("eps", 1e-8))
                self.transforms.append(Normalize(percentile_min=p_min, percentile_max=p_max, epsilon=eps))
            elif name == "GaussianNoise":
                mean: float = float(transform.get("mean", 0.0))
                std: float = float(transform.get("std", 0.0))
                p: float = float(transform.get("p", 0.0))
                self.transforms.append(GaussianNoise(mean=mean, std=std, p=p))
            elif name == "GaussianBlur":
                kernel_size: int = transform.get("kernel_size", 5)
                sigma: float = float(transform.get("sigma", 1.0))
                p: float = float(transform.get("p", 0.0))
                self.transforms.append(GaussianBlur(kernel_size=kernel_size, sigma=sigma, p=p))
            elif name == "GammaCorrection":
                gamma_range = transform.get("gamma_range", [0.7, 1.5])
                p: float = float(transform.get("p", 0.0))
                self.transforms.append(GammaCorrection(gamma_range=gamma_range, p=p))
            elif name == "BiasFieldAugmentation":
                alpha: float = float(transform.get("alpha", 1.0))
                p: float = float(transform.get("p", 0.0))
                self.transforms.append(BiasFieldAugmentation(alpha=alpha, p=p))
            else:
                raise ValueError(f"Unknown transform name: {name}")

    def __call__(self, img: np.ndarray, mask: np.ndarray | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Apply all transforms sequentially.

        :param img:  Image array or tensor.
        :param mask: Segmentation mask.
        :return: tuple(transformed_img, transformed_mask)
        """
        for transform in self.transforms:
            img, mask = transform(img, mask)
        return img, mask

    def __repr__(self) -> str:
        """
        String representation listing all transforms in the pipeline.
        """
        lines: list[str] = ["Transforms("]
        for t in self.transforms:
            lines.append(f"  {t}")
        lines.append(")")
        return "\n".join(lines)
