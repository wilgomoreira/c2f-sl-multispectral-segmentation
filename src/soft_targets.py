from __future__ import annotations

from typing import Any

import torch


def apply_false_positive_smoothing(
    soft_targets: torch.Tensor,
    hard_masks: torch.Tensor,
    fp_threshold: float = 0.7,
    smoothing_alpha: float = 0.5,
    target_value: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Soften suspicious background pixels with high calibrated teacher probability."""
    if soft_targets.shape != hard_masks.shape:
        raise ValueError(
            "soft_targets and hard_masks must have the same shape. "
            f"Received {tuple(soft_targets.shape)} and {tuple(hard_masks.shape)}."
        )
    if not 0.0 <= smoothing_alpha <= 1.0:
        raise ValueError(f"smoothing_alpha must be between 0.0 and 1.0. Received: {smoothing_alpha}")

    suspicious_fp = (hard_masks == 0) & (soft_targets > fp_threshold)
    soft_targets_new = soft_targets.clone()
    soft_targets_new[suspicious_fp] = (
        (1.0 - smoothing_alpha) * soft_targets[suspicious_fp]
        + smoothing_alpha * target_value
    )

    original_fp_values = soft_targets[suspicious_fp]
    smoothed_fp_values = soft_targets_new[suspicious_fp]
    stats = {
        "fp_suspicious_ratio": float(suspicious_fp.float().mean().item()),
        "original_soft_mean": float(soft_targets.mean().item()),
        "smoothed_soft_mean": float(soft_targets_new.mean().item()),
        "original_fp_mean": float(original_fp_values.mean().item()) if original_fp_values.numel() else 0.0,
        "smoothed_fp_mean": float(smoothed_fp_values.mean().item()) if smoothed_fp_values.numel() else 0.0,
    }
    return soft_targets_new, stats


def aggregate_smoothing_stats(batch_stats: list[dict[str, Any]]) -> dict[str, float]:
    if not batch_stats:
        return {
            "fp_suspicious_ratio": 0.0,
            "original_soft_mean": 0.0,
            "smoothed_soft_mean": 0.0,
            "original_fp_mean": 0.0,
            "smoothed_fp_mean": 0.0,
        }
    keys = [
        "fp_suspicious_ratio",
        "original_soft_mean",
        "smoothed_soft_mean",
        "original_fp_mean",
        "smoothed_fp_mean",
    ]
    return {key: float(sum(float(stats[key]) for stats in batch_stats) / len(batch_stats)) for key in keys}
