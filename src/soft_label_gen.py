from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .calibration import EnsembleCalibrator


def generate_soft_labels(
    teacher: torch.nn.Module,
    calibrator: EnsembleCalibrator,
    calib_method: str,
    train_dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> list[np.ndarray]:
    """Run calibrated teacher over train_dataset without augmentation.

    Returns raw calibrated probability maps, one (1, H, W) float32 array per sample,
    in dataset index order (shuffle=False is enforced).
    """
    loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    teacher.eval()
    soft_labels: list[np.ndarray] = []

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            logits = teacher(images)
            probs = calibrator.predict_single(logits, method=calib_method)
            if probs.shape != masks.shape:
                probs = F.interpolate(
                    probs,
                    size=masks.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            probs_cpu = probs.cpu().numpy()  # (B, 1, H, W)
            for i in range(probs_cpu.shape[0]):
                soft_labels.append(probs_cpu[i])  # (1, H, W)

    return soft_labels


def save_soft_labels(path: Path, soft_labels: list[np.ndarray]) -> None:
    """Save as a single (N, 1, H, W) .npy file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.stack(soft_labels, axis=0))


def load_soft_labels(path: Path) -> list[np.ndarray]:
    """Load file saved by save_soft_labels. Returns list of (1, H, W) arrays."""
    array = np.load(Path(path))  # (N, 1, H, W)
    return [array[i] for i in range(array.shape[0])]
