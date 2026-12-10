"""PyTorch dataset for an already prepared segmentation dataset.

Every manifest column named <task>_mask_path is one task (model head); every
sample of the dataset has a mask for each of its tasks.
"""

from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset


MASK_COLUMN_SUFFIX = "_mask_path"


def manifest_tasks(manifest):
    """Task names declared by a manifest's <task>_mask_path columns."""
    return [
        column[: -len(MASK_COLUMN_SUFFIX)]
        for column in manifest.columns
        if column.endswith(MASK_COLUMN_SUFFIX)
    ]


def read_manifest(dataset_dir):
    manifest_path = Path(dataset_dir) / "manifest.csv"
    manifest = pd.read_csv(manifest_path, dtype={"sample_id": str})
    if "mask_path" in manifest.columns:
        raise ValueError(
            f"{manifest_path} uses the old single 'mask_path' format; "
            "prepare it again with masks_<task> folders"
        )
    if not manifest_tasks(manifest):
        raise ValueError(f"{manifest_path} has no <task>{MASK_COLUMN_SUFFIX} columns")
    if manifest.isna().any().any():
        raise ValueError(f"{manifest_path} has empty cells; every sample needs every mask")
    return manifest


class SegmentationDataset(Dataset):
    def __init__(self, dataset_dir, sample_ids, image_size, num_classes, augmentation=None):
        self.image_size = image_size
        self.num_classes = num_classes
        self.augmentation = augmentation

        dataset_dir = Path(dataset_dir)
        manifest = read_manifest(dataset_dir)
        self.tasks = manifest_tasks(manifest)
        self.samples = manifest.set_index("sample_id").loc[[str(i) for i in sample_ids]].copy()
        for column in ["image_path"] + [f"{task}{MASK_COLUMN_SUFFIX}" for task in self.tasks]:
            self.samples[column] = self.samples[column].map(lambda path: dataset_dir / path)


    def _resize(self, array, is_mask):
        height, width = self.image_size
        image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), "L")
        mode = Image.Resampling.NEAREST if is_mask else Image.Resampling.BILINEAR
        dtype = np.uint8 if is_mask else np.float32
        return np.asarray(image.resize((width, height), mode), dtype=dtype)


    def _load_image(self, path):
        with Image.open(path) as image:
            array = np.asarray(image.convert("L"), dtype=np.float32)
        array = self._resize(array, is_mask=False)
        return np.clip(array / 255.0, 0.0, 1.0).astype(np.float32)


    def _load_mask(self, path):
        with Image.open(path) as image:
            mask = np.asarray(image.convert("L"), dtype=np.int64)

        invalid = np.unique(mask[(mask < 0) | (mask >= self.num_classes)])
        if invalid.size:
            raise ValueError(f"Invalid class IDs {invalid.tolist()} in mask: {path}")
        return mask


    def iter_masks(self, task_name):
        """Yield the resized mask of every sample for one task."""
        for path in self.samples[f"{task_name}{MASK_COLUMN_SUFFIX}"]:
            yield self._resize(self._load_mask(path), is_mask=True).astype(np.int64)


    def _augment(self, image, masks):
        """Augment the image; geometric transforms are applied identically to every mask."""
        # Horizontal flip
        if random.random() < self.augmentation["flip"]["probability"]:
            image = np.flip(image, 1).copy()
            masks = {task: np.flip(mask, 1).copy() for task, mask in masks.items()}

        # Rotation
        if random.random() < self.augmentation["rotation"]["probability"]:
            max_angle = self.augmentation["rotation"]["max_angle"]
            angle = random.uniform(-max_angle, max_angle)

            image_pil = Image.fromarray(np.clip(image * 255.0, 0, 255).astype(np.uint8), "L")
            image_pil = image_pil.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
            image = np.asarray(image_pil, dtype=np.float32) / 255.0

            rotated = {}
            for task, mask in masks.items():
                mask_pil = Image.fromarray(mask.astype(np.uint8), "L")
                mask_pil = mask_pil.rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0)
                rotated[task] = np.asarray(mask_pil, dtype=np.int64)
            masks = rotated

        # Intensity scaling and shifting
        if random.random() < self.augmentation["intensity"]["probability"]:
            scale_min = self.augmentation["intensity"]["scale_min"]
            scale_max = self.augmentation["intensity"]["scale_max"]
            shift_range = self.augmentation["intensity"]["shift"]
            scale = random.uniform(scale_min, scale_max)
            shift = random.uniform(-shift_range, shift_range)
            image = np.clip(image * scale + shift, 0, 1)

        # Gamma
        if random.random() < self.augmentation["gamma"]["probability"]:
            gamma = random.uniform(self.augmentation["gamma"]["min_gamma"], self.augmentation["gamma"]["max_gamma"])
            image = np.clip(image ** gamma, 0, 1)

        # Multiplicative noise
        if random.random() < self.augmentation["noise"]["probability"]:
            noise = np.random.normal(0, self.augmentation["noise"]["sigma"], image.shape)
            image = np.clip(image * (1.0 + noise), 0, 1).astype(np.float32)

        # Gaussian blur
        if random.random() < self.augmentation["gaussian_blur"]["probability"]:
            radius = random.uniform(self.augmentation["gaussian_blur"]["min_radius"], self.augmentation["gaussian_blur"]["max_radius"])

            image_pil = Image.fromarray(np.clip(image * 255.0, 0, 255).astype(np.uint8), "L")
            image_pil = image_pil.filter(ImageFilter.GaussianBlur(radius=radius))

            image = np.asarray(image_pil, dtype=np.float32) / 255.0

        return image.astype(np.float32), {task: mask.astype(np.int64) for task, mask in masks.items()}


    def __len__(self):
        return len(self.samples)


    def get_sample(self, index, augment=True):
        """Return (image [1,H,W], {task: resized mask}, {task: original-size mask})."""
        sample = self.samples.iloc[index]
        image = self._load_image(sample["image_path"])
        original_masks = {
            task_name: self._load_mask(sample[f"{task_name}{MASK_COLUMN_SUFFIX}"])
            for task_name in self.tasks
        }
        masks = {
            task_name: self._resize(mask, is_mask=True).astype(np.int64)
            for task_name, mask in original_masks.items()
        }

        if augment and self.augmentation and self.augmentation["enabled"]:
            image, masks = self._augment(image, masks)

        image_tensor = torch.from_numpy(image).float().unsqueeze(0)
        mask_tensors = {task: torch.from_numpy(mask).long() for task, mask in masks.items()}
        original_tensors = {task: torch.from_numpy(mask).long() for task, mask in original_masks.items()}
        return image_tensor, mask_tensors, original_tensors


    def __getitem__(self, index):
        return self.get_sample(index)


class SegmentationCollate:
    """Batch samples with different mask sets.

    A batch can mix datasets with different tasks. Returns images [B,1,H,W],
    masks {task: [B,H,W]}, original_masks {task: list of tensors or None} and
    has_mask {task: [B] bool}. Missing masks are zero-filled; use has_mask to skip them.
    """

    def __init__(self, tasks):
        self.tasks = list(tasks)

    def __call__(self, batch):
        images, masks, original_masks = zip(*batch)
        images = torch.stack(images)
        empty = torch.zeros(images.shape[-2:], dtype=torch.long)

        batch_masks, batch_originals, has_mask = {}, {}, {}
        for task in self.tasks:
            has_mask[task] = torch.tensor([task in sample for sample in masks], dtype=torch.bool)
            batch_masks[task] = torch.stack([sample.get(task, empty) for sample in masks])
            batch_originals[task] = [sample.get(task) for sample in original_masks]
        return images, batch_masks, batch_originals, has_mask
