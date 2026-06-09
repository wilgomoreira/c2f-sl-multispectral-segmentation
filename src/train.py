from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

from .losses import FocalLoss, build_teacher_loss, soft_label_bce_with_logits
from .soft_targets import aggregate_smoothing_stats, apply_false_positive_smoothing
from .utils import ensure_dir


def compute_pos_weight(masks: list) -> torch.Tensor:
    foreground = sum(float((mask > 0).sum()) for mask in masks)
    background = sum(float((mask == 0).sum()) for mask in masks)
    if foreground == 0:
        return torch.tensor([1.0], dtype=torch.float32)
    return torch.tensor([background / (foreground + 1e-6)], dtype=torch.float32)


def save_checkpoint(path: str | Path, model: torch.nn.Module, payload: dict[str, Any]) -> None:
    target = Path(path)
    ensure_dir(target.parent)
    torch.save({"model_state_dict": model.state_dict(), **payload}, target)


def load_checkpoint(path: str | Path, model: torch.nn.Module, map_location: torch.device) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint


def _make_scheduler(optimizer, factor: float, patience: int):
    return optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=factor, patience=patience)


def train_teacher(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    pos_weight: torch.Tensor,
    epochs: int,
    learning_rate: float,
    scheduler_factor: float,
    scheduler_patience: int,
    gradient_clip_norm: float,
) -> tuple[torch.nn.Module, list[dict[str, float]]]:
    criterion = build_teacher_loss(pos_weight=pos_weight.to(device))
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = _make_scheduler(optimizer, factor=scheduler_factor, patience=scheduler_patience)
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, float]] = []

    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0.0
        for images, masks in tqdm(train_loader, desc=f"Teacher {epoch + 1}/{epochs}"):
            images = images.to(device)
            masks = masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            if logits.shape != masks.shape:
                masks = F.interpolate(masks, size=logits.shape[-2:], mode="nearest")
            loss = criterion(logits, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            optimizer.step()
            train_loss_sum += loss.item() * images.size(0)

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                logits = model(images)
                if logits.shape != masks.shape:
                    masks = F.interpolate(masks, size=logits.shape[-2:], mode="nearest")
                val_loss_sum += criterion(logits, masks).item() * images.size(0)

        train_loss = train_loss_sum / len(train_loader.dataset)
        val_loss = val_loss_sum / len(val_loader.dataset)
        scheduler.step(val_loss)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, history


def train_student(
    model: torch.nn.Module,
    teacher: torch.nn.Module,
    calibrator,
    calib_method: str,
    train_loader,
    val_loader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    scheduler_factor: float,
    scheduler_patience: int,
    gradient_clip_norm: float,
    weight_mode: str = "uniform",
) -> tuple[torch.nn.Module, list[dict[str, float]]]:
    """Train the active student path with soft-only calibrated teacher targets."""
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = _make_scheduler(optimizer, factor=scheduler_factor, patience=scheduler_patience)
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, float]] = []
    teacher.eval()

    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0.0
        for images, masks in tqdm(train_loader, desc=f"Student {epoch + 1}/{epochs}"):
            images = images.to(device)
            masks = masks.to(device)
            with torch.no_grad():
                teacher_logits = teacher(images)
                soft_targets = calibrator.predict_single(teacher_logits, method=calib_method)
                if weight_mode == "confidence":
                    weights = (2.0 * torch.abs(soft_targets - 0.5)).detach()
                elif weight_mode == "inverse_confidence":
                    weights = (1.0 - 2.0 * torch.abs(soft_targets - 0.5)).detach()
                else:
                    weights = torch.ones_like(soft_targets)

            optimizer.zero_grad()
            student_logits = model(images)
            if student_logits.shape != soft_targets.shape:
                soft_targets = F.interpolate(soft_targets, size=student_logits.shape[-2:], mode="nearest")
                weights = F.interpolate(weights, size=student_logits.shape[-2:], mode="nearest")
                masks = F.interpolate(masks, size=student_logits.shape[-2:], mode="nearest")
            loss = soft_label_bce_with_logits(student_logits, soft_targets, weights=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            optimizer.step()
            train_loss_sum += loss.item() * images.size(0)

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                logits = model(images)
                if logits.shape != masks.shape:
                    masks = F.interpolate(masks, size=logits.shape[-2:], mode="nearest")
                val_loss_sum += F.binary_cross_entropy_with_logits(logits, masks).item() * images.size(0)

        train_loss = train_loss_sum / len(train_loader.dataset)
        val_loss = val_loss_sum / len(val_loader.dataset)
        scheduler.step(val_loss)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, history


def train_student_with_fp_smoothing(
    model: torch.nn.Module,
    teacher: torch.nn.Module,
    calibrator,
    calib_method: str,
    train_loader,
    val_loader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    scheduler_factor: float,
    scheduler_patience: int,
    gradient_clip_norm: float,
    fp_threshold: float = 0.7,
    smoothing_alpha: float = 0.5,
    target_value: float = 0.5,
    weight_mode: str = "uniform",
) -> tuple[torch.nn.Module, list[dict[str, float]], dict[str, float]]:
    """Train a soft-only student with FP-aware smoothing applied to calibrated teacher targets."""
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = _make_scheduler(optimizer, factor=scheduler_factor, patience=scheduler_patience)
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, float]] = []
    smoothing_stats_history: list[dict[str, float]] = []
    teacher.eval()

    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0.0
        epoch_smoothing_stats: list[dict[str, float]] = []
        for images, masks in tqdm(train_loader, desc=f"Student FP smoothing {epoch + 1}/{epochs}"):
            images = images.to(device)
            masks = masks.to(device)
            with torch.no_grad():
                teacher_logits = teacher(images)
                soft_targets = calibrator.predict_single(teacher_logits, method=calib_method)
                if soft_targets.shape != masks.shape:
                    masks_for_smoothing = F.interpolate(masks, size=soft_targets.shape[-2:], mode="nearest")
                else:
                    masks_for_smoothing = masks
                soft_targets, smoothing_stats = apply_false_positive_smoothing(
                    soft_targets=soft_targets,
                    hard_masks=masks_for_smoothing,
                    fp_threshold=fp_threshold,
                    smoothing_alpha=smoothing_alpha,
                    target_value=target_value,
                )
                if weight_mode == "confidence":
                    weights = (2.0 * torch.abs(soft_targets - 0.5)).detach()
                elif weight_mode == "inverse_confidence":
                    weights = (1.0 - 2.0 * torch.abs(soft_targets - 0.5)).detach()
                else:
                    weights = torch.ones_like(soft_targets)
                epoch_smoothing_stats.append(smoothing_stats)

            optimizer.zero_grad()
            student_logits = model(images)
            if student_logits.shape != soft_targets.shape:
                soft_targets = F.interpolate(soft_targets, size=student_logits.shape[-2:], mode="nearest")
                weights = F.interpolate(weights, size=student_logits.shape[-2:], mode="nearest")
                masks = F.interpolate(masks, size=student_logits.shape[-2:], mode="nearest")
            loss = soft_label_bce_with_logits(student_logits, soft_targets, weights=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            optimizer.step()
            train_loss_sum += loss.item() * images.size(0)

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                logits = model(images)
                if logits.shape != masks.shape:
                    masks = F.interpolate(masks, size=logits.shape[-2:], mode="nearest")
                val_loss_sum += F.binary_cross_entropy_with_logits(logits, masks).item() * images.size(0)

        train_loss = train_loss_sum / len(train_loader.dataset)
        val_loss = val_loss_sum / len(val_loader.dataset)
        scheduler.step(val_loss)
        epoch_stats = aggregate_smoothing_stats(epoch_smoothing_stats)
        smoothing_stats_history.append(epoch_stats)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss, **epoch_stats})
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, history, aggregate_smoothing_stats(smoothing_stats_history)


def train_with_focal_loss(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    scheduler_factor: float,
    scheduler_patience: int,
    gradient_clip_norm: float,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> tuple[torch.nn.Module, list[dict[str, float]]]:
    criterion = FocalLoss(alpha=alpha, gamma=gamma)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = _make_scheduler(optimizer, factor=scheduler_factor, patience=scheduler_patience)
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, float]] = []

    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0.0
        for images, masks in tqdm(train_loader, desc=f"Focal {epoch + 1}/{epochs}"):
            images = images.to(device)
            masks = masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            if logits.shape != masks.shape:
                masks = F.interpolate(masks, size=logits.shape[-2:], mode="nearest")
            loss = criterion(logits, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            optimizer.step()
            train_loss_sum += loss.item() * images.size(0)

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                logits = model(images)
                if logits.shape != masks.shape:
                    masks = F.interpolate(masks, size=logits.shape[-2:], mode="nearest")
                val_loss_sum += F.binary_cross_entropy_with_logits(logits, masks).item() * images.size(0)

        train_loss = train_loss_sum / len(train_loader.dataset)
        val_loss = val_loss_sum / len(val_loader.dataset)
        scheduler.step(val_loss)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, history


def train_with_soft_labels(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    scheduler_factor: float,
    scheduler_patience: int,
    gradient_clip_norm: float,
) -> tuple[torch.nn.Module, list[dict[str, float]]]:
    """Train a fresh model on pre-computed, class-adaptively smoothed soft labels.

    train_loader yields (images, smoothed_soft_targets).
    val_loader yields (images, hard_masks) and is used only for early stopping.
    """
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = _make_scheduler(optimizer, factor=scheduler_factor, patience=scheduler_patience)
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, float]] = []

    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0.0
        for images, soft_targets in tqdm(train_loader, desc=f"Adaptive student {epoch + 1}/{epochs}"):
            images = images.to(device)
            soft_targets = soft_targets.to(device)
            optimizer.zero_grad()
            logits = model(images)
            if logits.shape != soft_targets.shape:
                soft_targets = F.interpolate(
                    soft_targets, size=logits.shape[-2:], mode="bilinear", align_corners=False
                )
            loss = criterion(logits, soft_targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            optimizer.step()
            train_loss_sum += loss.item() * images.size(0)

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                logits = model(images)
                if logits.shape != masks.shape:
                    masks = F.interpolate(masks, size=logits.shape[-2:], mode="nearest")
                val_loss_sum += F.binary_cross_entropy_with_logits(logits, masks).item() * images.size(0)

        train_loss = train_loss_sum / len(train_loader.dataset)
        val_loss = val_loss_sum / len(val_loader.dataset)
        scheduler.step(val_loss)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, history
