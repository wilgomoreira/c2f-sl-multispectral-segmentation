from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_teacher_loss(pos_weight: torch.Tensor) -> nn.Module:
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def soft_label_bce_with_logits(
    student_logits: torch.Tensor,
    soft_targets: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    loss_map = F.binary_cross_entropy_with_logits(student_logits, soft_targets, reduction="none")
    if weights is None:
        return loss_map.mean()
    return (loss_map * weights).sum() / (weights.sum() + 1e-8)


class FocalLoss(nn.Module):
    """Binary focal loss for single-channel segmentation.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    where alpha_t = alpha for foreground pixels, (1 - alpha) for background.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        # exp(-bce) == p_t: sigmoid(x) for y=1, 1-sigmoid(x) for y=0
        p_t = torch.exp(-bce)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        return (alpha_t * (1.0 - p_t).pow(self.gamma) * bce).mean()
