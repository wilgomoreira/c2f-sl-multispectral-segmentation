from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def iou_score(probs: np.ndarray, targets: np.ndarray, threshold: float = 0.5, eps: float = 1e-6) -> float:
    preds = (probs > threshold).astype(np.float32)
    targets = targets.astype(np.float32)
    intersection = float((preds * targets).sum())
    union = float(preds.sum() + targets.sum() - intersection)
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return (intersection + eps) / (union + eps)


def expected_calibration_error(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    probs = probs.flatten()
    targets = targets.flatten()
    boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for idx in range(n_bins):
        in_bin = (probs > boundaries[idx]) & (probs <= boundaries[idx + 1])
        if in_bin.any():
            bin_acc = targets[in_bin].mean()
            bin_conf = probs[in_bin].mean()
            ece += abs(bin_acc - bin_conf) * in_bin.mean()
    return float(ece)


def maximum_calibration_error(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    probs = probs.flatten()
    targets = targets.flatten()
    boundaries = np.linspace(0, 1, n_bins + 1)
    mce = 0.0
    for idx in range(n_bins):
        in_bin = (probs > boundaries[idx]) & (probs <= boundaries[idx + 1])
        if in_bin.any():
            bin_acc = targets[in_bin].mean()
            bin_conf = probs[in_bin].mean()
            mce = max(mce, abs(bin_acc - bin_conf))
    return float(mce)


def brier_score(probs: np.ndarray, targets: np.ndarray) -> float:
    probs = probs.flatten()
    targets = targets.flatten()
    return float(np.mean((probs - targets) ** 2))


def log_loss_mean(probs: np.ndarray, targets: np.ndarray, epsilon: float = 1e-7) -> float:
    probs = np.clip(probs.flatten(), epsilon, 1.0 - epsilon)
    targets = targets.flatten()
    return float(-np.mean(targets * np.log(probs) + (1.0 - targets) * np.log(1.0 - probs)))


def auroc_score(probs: np.ndarray, targets: np.ndarray) -> float:
    probs = probs.flatten()
    targets = targets.flatten()
    try:
        return float(roc_auc_score(targets, probs))
    except Exception:
        return 0.5


def binary_segmentation_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    threshold: float = 0.5,
    eps: float = 1e-6,
) -> dict[str, float]:
    probs = probs.flatten()
    targets = targets.flatten().astype(np.int32)
    preds = (probs >= threshold).astype(np.int32)

    true_positive = int(((preds == 1) & (targets == 1)).sum())
    false_positive = int(((preds == 1) & (targets == 0)).sum())
    false_negative = int(((preds == 0) & (targets == 1)).sum())
    true_negative = int(((preds == 0) & (targets == 0)).sum())

    precision = true_positive / (true_positive + false_positive + eps)
    recall = true_positive / (true_positive + false_negative + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    false_positive_rate = false_positive / (false_positive + true_negative + eps)

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_positive_rate": float(false_positive_rate),
        "true_positive_pixels": true_positive,
        "false_positive_pixels": false_positive,
        "false_negative_pixels": false_negative,
        "true_negative_pixels": true_negative,
    }


def probability_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    model_name: str,
    threshold: float = 0.5,
    ece_bins: int = 15,
    include_segmentation_metrics: bool = False,
) -> dict[str, Any]:
    probs_np = probs.flatten()
    masks_np = targets.flatten().astype(np.int32)
    metrics = {
        "model": model_name,
        "threshold": threshold,
        "iou": iou_score(probs_np, masks_np, threshold=threshold),
        "ece": expected_calibration_error(probs_np, masks_np, n_bins=ece_bins),
        "mce": maximum_calibration_error(probs_np, masks_np, n_bins=ece_bins),
        "brier": brier_score(probs_np, masks_np),
        "llm": log_loss_mean(probs_np, masks_np),
        "auroc": auroc_score(probs_np, masks_np),
        "accuracy": float(np.mean((probs_np >= threshold) == masks_np)),
        "y_true": masks_np.tolist(),
        "y_probs": probs_np.tolist(),
    }
    if include_segmentation_metrics:
        metrics.update(binary_segmentation_metrics(probs_np, masks_np, threshold=threshold))
    return metrics


def find_best_threshold_by_iou(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    threshold_grid: list[float] | np.ndarray,
) -> tuple[float, float]:
    """Legacy helper retained for offline analysis; the active pipeline uses threshold 0.5."""
    model.eval()
    all_probs: list[torch.Tensor] = []
    all_masks: list[torch.Tensor] = []
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            logits = model(images)
            probs = torch.sigmoid(logits)
            if probs.shape != masks.shape:
                masks = F.interpolate(masks, size=probs.shape[-2:], mode="nearest")
            all_probs.append(probs.cpu())
            all_masks.append(masks.cpu())
    merged_probs = torch.cat(all_probs, dim=0).numpy()
    merged_masks = torch.cat(all_masks, dim=0).numpy()
    best_threshold = 0.5
    best_iou = -1.0
    for threshold in threshold_grid:
        score = iou_score(merged_probs, merged_masks, threshold=float(threshold))
        if score > best_iou:
            best_iou = score
            best_threshold = float(threshold)
    return best_threshold, best_iou


def evaluate_model(
    model: torch.nn.Module,
    loader,
    model_name: str,
    device: torch.device,
    threshold: float = 0.5,
    ece_bins: int = 15,
    include_segmentation_metrics: bool = False,
) -> dict[str, Any]:
    model.eval()
    all_probs: list[torch.Tensor] = []
    all_masks: list[torch.Tensor] = []
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            logits = model(images)
            probs = torch.sigmoid(logits)
            if probs.shape != masks.shape:
                masks = F.interpolate(masks, size=probs.shape[-2:], mode="nearest")
            all_probs.append(probs.cpu())
            all_masks.append(masks.cpu())

    probs_np = torch.cat(all_probs, dim=0).numpy().flatten()
    masks_np = torch.cat(all_masks, dim=0).numpy().flatten().astype(np.int32)

    return probability_metrics(
        probs_np,
        masks_np,
        model_name=model_name,
        threshold=threshold,
        ece_bins=ece_bins,
        include_segmentation_metrics=include_segmentation_metrics,
    )
