from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import glob

import numpy as np
import tifffile as tiff
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from .utils import ensure_dir, load_json, save_json


@dataclass
class FrozenSplit:
    dataset_name: str
    seed: int
    num_samples: int
    train_indices: list[int]
    val_indices: list[int]
    test_indices: list[int]

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_name": self.dataset_name,
            "seed": self.seed,
            "num_samples": self.num_samples,
            "train_indices": self.train_indices,
            "val_indices": self.val_indices,
            "test_indices": self.test_indices,
        }


def load_specific_datasets(base_path: str, dataset_names: list[str], binarize: bool = True, max_channels: int = 5):
    all_images: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []
    datasets_info: dict[str, dict[str, object]] = {}

    for dataset in dataset_names:
        images_list: list[np.ndarray] = []
        masks_list: list[np.ndarray] = []
        global_min = float("inf")
        global_max = float("-inf")

        if dataset == "valdoeiro":
            image_pattern = Path(base_path) / dataset / "altum" / "images" / "*.npy"
            mask_pattern = Path(base_path) / dataset / "altum" / "masks" / "*.npy"
            image_files = sorted(glob.glob(str(image_pattern)))
            mask_files = sorted(glob.glob(str(mask_pattern)))
            for img_file, mask_file in zip(image_files, mask_files):
                image = np.load(img_file)
                if image.ndim == 3 and image.shape[-1] > max_channels:
                    image = image[..., :max_channels]
                mask = np.load(mask_file)
                images_list.append(image)
                masks_list.append(mask)
                global_min = min(global_min, float(image.min()))
                global_max = max(global_max, float(image.max()))
        else:
            image_pattern = Path(base_path) / dataset / "altum" / "images" / "*.tif"
            mask_pattern = Path(base_path) / dataset / "altum" / "masks" / "*.tif"
            image_files = sorted(glob.glob(str(image_pattern)))
            mask_files = sorted(glob.glob(str(mask_pattern)))
            for img_file, mask_file in zip(image_files, mask_files):
                image = tiff.imread(img_file)
                if image.ndim == 3 and image.shape[-1] > max_channels:
                    image = image[..., :max_channels]
                mask = tiff.imread(mask_file)
                images_list.append(image)
                masks_list.append(mask)
                global_min = min(global_min, float(image.min()))
                global_max = max(global_max, float(image.max()))

        clean_masks: list[np.ndarray] = []
        for mask in masks_list:
            if mask.ndim == 3 and mask.shape[-1] == 3:
                mask = mask[..., 0]
            if mask.ndim == 2:
                mask = mask[..., np.newaxis]
            if binarize:
                mask = (mask > 0).astype(np.float32)
            clean_masks.append(mask)

        datasets_info[dataset] = {
            "shape_images": [image.shape for image in images_list],
            "shape_masks": [mask.shape for mask in clean_masks],
            "unique_values_masks": [np.unique(mask).tolist() for mask in clean_masks],
            "num_samples": len(images_list),
            "image_min": global_min,
            "image_max": global_max,
        }
        all_images.extend(images_list)
        all_masks.extend(clean_masks)

    return all_images, all_masks, datasets_info


def print_datasets_info(datasets_info: dict[str, dict[str, object]], total_images: int, total_masks: int) -> None:
    print("=" * 60)
    print("DATASETS INFORMATION")
    print("=" * 60)
    for dataset_name, info in datasets_info.items():
        unique_summary = sorted({value for unique in info["unique_values_masks"] for value in unique})
        print(f"{dataset_name.upper()} ({info['num_samples']} samples)")
        print(f"  Image shape: {info['shape_images'][0]}")
        print(f"  Mask shape: {info['shape_masks'][0]}")
        print(f"  Image range: [{info['image_min']}, {info['image_max']}]")
        print(f"  Mask values: {unique_summary}")
    print(f"Total: {total_images} images, {total_masks} masks")


class GreenDataset(Dataset):
    def __init__(
        self,
        images: list[np.ndarray],
        masks: list[np.ndarray],
        max_channels: int = 5,
        img_size: int = 224,
        augment: bool = False,
    ) -> None:
        self.images = images
        self.masks = masks
        self.max_channels = max_channels
        self.img_size = img_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        image = self.images[idx].astype(np.float32)
        mask = self.masks[idx].astype(np.float32)

        height, width, channels = image.shape
        if channels < self.max_channels:
            padding = np.zeros((height, width, self.max_channels - channels), dtype=np.float32)
            image = np.concatenate([image, padding], axis=2)
        elif channels > self.max_channels:
            image = image[..., : self.max_channels]

        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float()
        mask_tensor = torch.from_numpy(mask).permute(2, 0, 1).float()

        image_tensor = F.interpolate(
            image_tensor.unsqueeze(0),
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        mask_tensor = F.interpolate(
            mask_tensor.unsqueeze(0),
            size=(self.img_size, self.img_size),
            mode="nearest",
        ).squeeze(0)

        if self.augment:
            if torch.rand(1).item() > 0.5:
                image_tensor = torch.flip(image_tensor, [-1])
                mask_tensor = torch.flip(mask_tensor, [-1])
            if torch.rand(1).item() > 0.5:
                image_tensor = torch.flip(image_tensor, [-2])
                mask_tensor = torch.flip(mask_tensor, [-2])
            if torch.rand(1).item() > 0.5:
                rotations = int(torch.randint(1, 4, (1,)).item())
                image_tensor = torch.rot90(image_tensor, rotations, [-2, -1])
                mask_tensor = torch.rot90(mask_tensor, rotations, [-2, -1])

        return image_tensor, mask_tensor


def create_frozen_split(num_samples: int, dataset_name: str, seed: int) -> FrozenSplit:
    indices = list(range(num_samples))
    train_indices, temp_indices = train_test_split(indices, test_size=0.30, random_state=seed)
    val_indices, test_indices = train_test_split(temp_indices, test_size=0.50, random_state=seed)
    return FrozenSplit(
        dataset_name=dataset_name,
        seed=seed,
        num_samples=num_samples,
        train_indices=sorted(train_indices),
        val_indices=sorted(val_indices),
        test_indices=sorted(test_indices),
    )


def save_split_indices(path: str | Path, split: FrozenSplit) -> None:
    save_json(path, split.to_dict())


def load_split_indices(path: str | Path) -> FrozenSplit:
    payload = load_json(path)
    return FrozenSplit(
        dataset_name=payload["dataset_name"],
        seed=payload["seed"],
        num_samples=payload.get("num_samples", 0),
        train_indices=payload["train_indices"],
        val_indices=payload["val_indices"],
        test_indices=payload["test_indices"],
    )


def get_or_create_split(path: str | Path, dataset_name: str, num_samples: int, seed: int) -> FrozenSplit:
    split_path = Path(path)
    ensure_dir(split_path.parent)
    if split_path.exists():
        split = load_split_indices(split_path)
        if split.dataset_name != dataset_name:
            raise ValueError(
                f"Existing split dataset mismatch at {split_path}: expected {dataset_name}, found {split.dataset_name}"
            )
        if split.seed != seed:
            raise ValueError(f"Existing split seed mismatch at {split_path}: expected {seed}, found {split.seed}")
        if split.num_samples not in {0, num_samples}:
            raise ValueError(
                f"Existing split sample-count mismatch at {split_path}: expected {num_samples}, found {split.num_samples}"
            )
        split.num_samples = num_samples
        return split
    split = create_frozen_split(num_samples=num_samples, dataset_name=dataset_name, seed=seed)
    save_split_indices(split_path, split)
    return split


def subset_by_indices(items: list[np.ndarray], indices: list[int]) -> list[np.ndarray]:
    return [items[index] for index in indices]


class SoftLabelDataset(Dataset):
    """Training dataset that loads pre-computed soft labels and applies class-adaptive smoothing."""

    def __init__(
        self,
        images: list[np.ndarray],
        masks: list[np.ndarray],
        soft_labels: list[np.ndarray],  # raw calibrated probs, shape (1, H, W) per sample
        alpha_fg: float,
        alpha_bg: float,
        max_channels: int = 5,
        img_size: int = 224,
        augment: bool = False,
    ) -> None:
        self.images = images
        self.masks = masks
        self.soft_labels = soft_labels
        self.alpha_fg = alpha_fg
        self.alpha_bg = alpha_bg
        self.max_channels = max_channels
        self.img_size = img_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        image = self.images[idx].astype(np.float32)
        mask = self.masks[idx].astype(np.float32)
        soft_label = self.soft_labels[idx].astype(np.float32)  # (1, H, W)

        height, width, channels = image.shape
        if channels < self.max_channels:
            padding = np.zeros((height, width, self.max_channels - channels), dtype=np.float32)
            image = np.concatenate([image, padding], axis=2)
        elif channels > self.max_channels:
            image = image[..., : self.max_channels]

        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float()
        mask_tensor = torch.from_numpy(mask).permute(2, 0, 1).float()  # (1, H, W)
        soft_tensor = torch.from_numpy(soft_label).float()              # (1, H, W)

        image_tensor = F.interpolate(
            image_tensor.unsqueeze(0),
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        mask_tensor = F.interpolate(
            mask_tensor.unsqueeze(0),
            size=(self.img_size, self.img_size),
            mode="nearest",
        ).squeeze(0)
        soft_tensor = F.interpolate(
            soft_tensor.unsqueeze(0),
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        if self.augment:
            if torch.rand(1).item() > 0.5:
                image_tensor = torch.flip(image_tensor, [-1])
                mask_tensor = torch.flip(mask_tensor, [-1])
                soft_tensor = torch.flip(soft_tensor, [-1])
            if torch.rand(1).item() > 0.5:
                image_tensor = torch.flip(image_tensor, [-2])
                mask_tensor = torch.flip(mask_tensor, [-2])
                soft_tensor = torch.flip(soft_tensor, [-2])
            if torch.rand(1).item() > 0.5:
                rotations = int(torch.randint(1, 4, (1,)).item())
                image_tensor = torch.rot90(image_tensor, rotations, [-2, -1])
                mask_tensor = torch.rot90(mask_tensor, rotations, [-2, -1])
                soft_tensor = torch.rot90(soft_tensor, rotations, [-2, -1])

        # class-adaptive smoothing: fg pixels (y=1) use alpha_fg, bg pixels (y=0) use alpha_bg
        alpha = mask_tensor * self.alpha_fg + (1.0 - mask_tensor) * self.alpha_bg
        smoothed_target = (1.0 - alpha) * soft_tensor + alpha * 0.5

        return image_tensor, smoothed_target
