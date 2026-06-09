from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import copy
import csv
import gc

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from .calibration import ACTIVE_CALIBRATION_METHODS, EnsembleCalibrator
from .config import ExperimentConfig, format_experiment_config
from .data import GreenDataset, get_or_create_split, load_specific_datasets, print_datasets_info, subset_by_indices
from .evaluate import evaluate_model
from .losses import soft_label_bce_with_logits
from .models import get_model
from .pipeline import FIXED_EVALUATION_THRESHOLD, _validate_teacher_checkpoint, collect_logits_and_masks
from .train import compute_pos_weight, load_checkpoint, save_checkpoint, train_student, train_teacher
from .utils import ensure_dir, get_timestamp, save_json, seed_everything, setup_logger


ACTIVE_CASCADE_METHODS = ["simple_cascade", "anchored_cascade", "monitored_cascade"]
MONITORED_SELECTION_METRICS = ["iou", "iou_ece"]


@dataclass
class CascadePaths:
    run_dir: Path
    result_json: Path
    result_csv: Path
    config_json: Path
    split_json: Path
    teacher0_checkpoint: Path
    student1_checkpoint: Path
    student2_checkpoint: Path
    train_log_json: Path
    calibrator0_json: Path
    calibrator1_json: Path
    log_file: Path


@dataclass
class CascadeDataLoaders:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    train_masks: list[Any]
    split_reused: bool


def build_cascade_paths(config: ExperimentConfig, dataset_name: str, run_name: str | None = None) -> CascadePaths:
    suffix = run_name or f"{config.output.experiment_name}_{dataset_name}_{get_timestamp()}"
    run_dir = ensure_dir(Path(config.output.results_dir) / suffix)
    checkpoint_dir = ensure_dir(Path(config.output.checkpoints_dir))
    split_dir = ensure_dir(Path(config.output.splits_dir))
    log_dir = ensure_dir(Path(config.output.logs_dir))
    model_id = f"{dataset_name}_{config.model.name}"
    channel_seed = f"c{config.model.input_channels}_seed{config.runtime.seed}"
    beta_label = f"{config.cascade.beta:g}"
    if config.cascade.method == "anchored_cascade":
        student2_name = f"student2_{model_id}_{config.calibration.method}_anchored_beta{beta_label}_{channel_seed}.pt"
    elif config.cascade.method == "monitored_cascade":
        student2_name = f"student2_{model_id}_{config.calibration.method}_monitored_cascade_{channel_seed}.pt"
    else:
        student2_name = f"student2_{model_id}_{config.calibration.method}_simple_{channel_seed}.pt"
    return CascadePaths(
        run_dir=run_dir,
        result_json=run_dir / "metrics.json",
        result_csv=run_dir / "metrics.csv",
        config_json=run_dir / "config.json",
        split_json=split_dir / f"{dataset_name}_seed{config.runtime.seed}.json",
        teacher0_checkpoint=checkpoint_dir / f"teacher_{model_id}_{channel_seed}.pt",
        student1_checkpoint=checkpoint_dir / f"student1_{model_id}_{config.calibration.method}_{channel_seed}.pt",
        student2_checkpoint=checkpoint_dir / student2_name,
        train_log_json=run_dir / "training_logs.json",
        calibrator0_json=run_dir / "calibrator0.json",
        calibrator1_json=run_dir / "calibrator1.json",
        log_file=log_dir / f"{suffix}.log",
    )


def _make_calibrator(config: ExperimentConfig) -> EnsembleCalibrator:
    return EnsembleCalibrator(
        max_calibration_samples=config.calibration.max_calibration_samples,
        temperature_min=config.calibration.temperature_min,
        temperature_max=config.calibration.temperature_max,
        temperature_steps=config.calibration.temperature_steps,
        ece_bins=config.calibration.ece_bins,
    )


def _legacy_teacher0_checkpoint_path(config: ExperimentConfig, dataset_name: str) -> Path:
    model_id = f"{dataset_name}_{config.model.name}"
    channel_seed = f"c{config.model.input_channels}_seed{config.runtime.seed}"
    return Path(config.output.checkpoints_dir) / f"teacher0_{model_id}_{channel_seed}.pt"


def _prepare_loaders(config: ExperimentConfig, dataset_name: str, split_path: Path) -> CascadeDataLoaders:
    images, masks, info = load_specific_datasets(
        base_path=config.dataset.base_path,
        dataset_names=[dataset_name],
        binarize=config.dataset.binarize_masks,
        max_channels=config.dataset.max_channels,
    )
    print_datasets_info(info, len(images), len(masks))

    split_reused = split_path.exists()
    split = get_or_create_split(
        path=split_path,
        dataset_name=dataset_name,
        num_samples=len(images),
        seed=config.runtime.seed,
    )

    train_images = subset_by_indices(images, split.train_indices)
    val_images = subset_by_indices(images, split.val_indices)
    test_images = subset_by_indices(images, split.test_indices)
    train_masks = subset_by_indices(masks, split.train_indices)
    val_masks = subset_by_indices(masks, split.val_indices)
    test_masks = subset_by_indices(masks, split.test_indices)

    train_dataset = GreenDataset(
        train_images,
        train_masks,
        max_channels=config.dataset.max_channels,
        img_size=config.dataset.image_size,
        augment=True,
    )
    val_dataset = GreenDataset(
        val_images,
        val_masks,
        max_channels=config.dataset.max_channels,
        img_size=config.dataset.image_size,
        augment=False,
    )
    test_dataset = GreenDataset(
        test_images,
        test_masks,
        max_channels=config.dataset.max_channels,
        img_size=config.dataset.image_size,
        augment=False,
    )

    loader_kwargs = {
        "batch_size": config.distillation.batch_size,
        "num_workers": config.runtime.num_workers,
        "pin_memory": config.runtime.pin_memory,
    }
    return CascadeDataLoaders(
        train_loader=DataLoader(train_dataset, shuffle=True, **loader_kwargs),
        val_loader=DataLoader(val_dataset, shuffle=False, **loader_kwargs),
        test_loader=DataLoader(test_dataset, shuffle=False, **loader_kwargs),
        train_masks=train_masks,
        split_reused=split_reused,
    )


def _checkpoint_matches(
    checkpoint: dict[str, Any],
    config: ExperimentConfig,
    dataset_name: str,
    expected_stage: str,
    expected_calibration_method: str | None = None,
) -> bool:
    if checkpoint.get("dataset_name") != dataset_name:
        return False
    if checkpoint.get("model_stage") != expected_stage:
        return False
    if expected_calibration_method is not None and checkpoint.get("calibration_method") != expected_calibration_method:
        return False

    checkpoint_config = checkpoint.get("config", {})
    current_config = config.to_dict()
    for section in ("distillation",):
        if checkpoint_config.get(section) != current_config.get(section):
            return False
    if checkpoint_config.get("runtime", {}).get("seed") != config.runtime.seed:
        return False
    checkpoint_dataset_config = checkpoint_config.get("dataset", {})
    current_dataset_config = current_config.get("dataset", {})
    for key in ("max_channels", "image_size", "binarize_masks"):
        if checkpoint_dataset_config.get(key) != current_dataset_config.get(key):
            return False

    model_config = checkpoint_config.get("model", {})
    if model_config.get("name") != config.model.name:
        return False
    if model_config.get("input_channels") != config.model.input_channels:
        return False
    if model_config.get("pretrained") != config.model.pretrained:
        return False
    if expected_calibration_method is not None:
        checkpoint_calibration = checkpoint_config.get("calibration", {})
        if checkpoint_calibration.get("method") != expected_calibration_method:
            return False
        current_calibration = current_config.get("calibration", {})
        for key in ("max_calibration_samples", "temperature_min", "temperature_max", "temperature_steps", "ece_bins"):
            if checkpoint_calibration.get(key) != current_calibration.get(key):
                return False
    return True


def _load_matching_checkpoint(
    path: Path,
    model: torch.nn.Module,
    device: torch.device,
    config: ExperimentConfig,
    dataset_name: str,
    expected_stage: str,
    expected_calibration_method: str | None = None,
) -> tuple[bool, list[dict[str, float]]]:
    if not path.exists():
        return False, []
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not _checkpoint_matches(
        checkpoint=checkpoint,
        config=config,
        dataset_name=dataset_name,
        expected_stage=expected_stage,
        expected_calibration_method=expected_calibration_method,
    ):
        return False, []
    model.load_state_dict(checkpoint["model_state_dict"])
    return True, checkpoint.get("history", [])


def _metric_row(
    dataset_name: str,
    model_stage: str,
    cascade_method: str,
    calibration_method: str,
    beta: float,
    results: dict[str, Any],
) -> dict[str, Any]:
    return {
        "dataset": dataset_name,
        "model_stage": model_stage,
        "cascade_method": cascade_method,
        "calibration_method": calibration_method,
        "beta": beta,
        "iou": results["iou"],
        "ece": results["ece"],
        "brier": results["brier"],
        "llm": results["llm"],
        "auroc": results["auroc"],
        "accuracy": results["accuracy"],
        "f1": results.get("f1"),
        "false_positive_rate": results.get("false_positive_rate"),
    }


def _write_stage_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "dataset",
        "model_stage",
        "cascade_method",
        "calibration_method",
        "beta",
        "iou",
        "ece",
        "brier",
        "llm",
        "auroc",
        "accuracy",
        "f1",
        "false_positive_rate",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _monitored_metric_row(
    dataset_name: str,
    model_stage: str,
    calibration_method: str,
    selection_metric: str,
    lambda_ece: float,
    selected_stage: str,
    selection_score: float | str,
    validation_results: dict[str, Any],
    test_results: dict[str, Any],
) -> dict[str, Any]:
    return {
        "dataset": dataset_name,
        "model_stage": model_stage,
        "cascade_method": "monitored_cascade",
        "calibration_method": calibration_method,
        "selection_metric": selection_metric,
        "lambda_ece": lambda_ece,
        "selected_stage": selected_stage,
        "validation_iou": validation_results["iou"],
        "validation_ece": validation_results["ece"],
        "selection_score": selection_score,
        "test_iou": test_results["iou"],
        "test_ece": test_results["ece"],
        "test_brier": test_results["brier"],
        "test_llm": test_results["llm"],
        "test_auroc": test_results["auroc"],
        "test_accuracy": test_results["accuracy"],
        "test_f1": test_results.get("f1"),
        "test_false_positive_rate": test_results.get("false_positive_rate"),
    }


def _write_monitored_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "dataset",
        "model_stage",
        "cascade_method",
        "calibration_method",
        "selection_metric",
        "lambda_ece",
        "selected_stage",
        "validation_iou",
        "validation_ece",
        "selection_score",
        "test_iou",
        "test_ece",
        "test_brier",
        "test_llm",
        "test_auroc",
        "test_accuracy",
        "test_f1",
        "test_false_positive_rate",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _strip_prediction_arrays(results: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in results.items() if key not in {"y_true", "y_probs"}}


def _monitored_selection_score(results: dict[str, Any], selection_metric: str, lambda_ece: float) -> float:
    if selection_metric == "iou":
        return float(results["iou"])
    if selection_metric == "iou_ece":
        return float(results["iou"] - lambda_ece * results["ece"])
    raise ValueError(f"Unsupported monitored cascade selection_metric: {selection_metric}")


def _train_student_with_anchored_targets(
    model: torch.nn.Module,
    teacher0: torch.nn.Module,
    student1: torch.nn.Module,
    calibrator0: EnsembleCalibrator,
    calibrator1: EnsembleCalibrator,
    calib_method: str,
    beta: float,
    train_loader,
    val_loader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    scheduler_factor: float,
    scheduler_patience: int,
    gradient_clip_norm: float,
) -> tuple[torch.nn.Module, list[dict[str, float]]]:
    """Train Student2 from a scalar-beta blend of Teacher0 and Student1 calibrated probabilities."""
    teacher0.eval()
    student1.eval()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=scheduler_factor,
        patience=scheduler_patience,
    )
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, float]] = []

    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0.0
        for images, masks in tqdm(train_loader, desc=f"Student2 anchored {epoch + 1}/{epochs}"):
            images = images.to(device)
            masks = masks.to(device)
            with torch.no_grad():
                teacher0_logits = teacher0(images)
                student1_logits = student1(images)
                teacher0_probs = calibrator0.predict_single(teacher0_logits, method=calib_method)
                student1_probs = calibrator1.predict_single(student1_logits, method=calib_method)
                if teacher0_probs.shape != student1_probs.shape:
                    teacher0_probs = F.interpolate(
                        teacher0_probs,
                        size=student1_probs.shape[-2:],
                        mode="nearest",
                    )
                soft_targets = beta * student1_probs + (1.0 - beta) * teacher0_probs
                weights = torch.ones_like(soft_targets)

            optimizer.zero_grad()
            student2_logits = model(images)
            if student2_logits.shape != soft_targets.shape:
                soft_targets = F.interpolate(soft_targets, size=student2_logits.shape[-2:], mode="nearest")
                weights = F.interpolate(weights, size=student2_logits.shape[-2:], mode="nearest")
                masks = F.interpolate(masks, size=student2_logits.shape[-2:], mode="nearest")
            loss = soft_label_bce_with_logits(student2_logits, soft_targets, weights=weights)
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


def run_single_dataset_cascade(
    config: ExperimentConfig,
    dataset_name: str,
    run_name: str | None = None,
) -> dict[str, Any]:
    if config.calibration.method not in ACTIVE_CALIBRATION_METHODS:
        raise ValueError(
            "The cascade experiment supports only these calibrators: "
            f"{', '.join(ACTIVE_CALIBRATION_METHODS)}. "
            f"Received: {config.calibration.method}"
        )
    if config.cascade.method not in ACTIVE_CASCADE_METHODS:
        raise ValueError(
            "The cascade experiment supports only these methods: "
            f"{', '.join(ACTIVE_CASCADE_METHODS)}. "
            f"Received: {config.cascade.method}"
        )
    if not 0.0 <= config.cascade.beta <= 1.0:
        raise ValueError(f"cascade.beta must be between 0.0 and 1.0. Received: {config.cascade.beta}")
    if config.cascade.selection_metric not in MONITORED_SELECTION_METRICS:
        raise ValueError(
            "cascade.selection_metric supports only these metrics: "
            f"{', '.join(MONITORED_SELECTION_METRICS)}. "
            f"Received: {config.cascade.selection_metric}"
        )
    if config.cascade.lambda_ece < 0.0:
        raise ValueError(f"cascade.lambda_ece must be non-negative. Received: {config.cascade.lambda_ece}")
    if config.cascade.method == "monitored_cascade" and config.cascade.max_generations != 2:
        raise ValueError(
            "monitored_cascade currently supports exactly 2 student generations. "
            f"Received: {config.cascade.max_generations}"
        )

    seed_everything(config.runtime.seed, deterministic=config.runtime.deterministic)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if config.runtime.device == "auto"
        else torch.device(config.runtime.device)
    )
    paths = build_cascade_paths(config=config, dataset_name=dataset_name, run_name=run_name)
    logger = setup_logger(f"cascade_{dataset_name}_{paths.run_dir.name}", paths.log_file)
    logger.info("Starting cascade pipeline for %s", dataset_name)
    logger.info(format_experiment_config(config))

    loaders = _prepare_loaders(config=config, dataset_name=dataset_name, split_path=paths.split_json)

    teacher0_reused = False
    teacher0 = get_model(config.model.name, config.model.input_channels, pretrained=config.model.pretrained).to(device)
    if config.runtime.reuse_teacher_checkpoint:
        if paths.teacher0_checkpoint.exists():
            checkpoint = load_checkpoint(paths.teacher0_checkpoint, teacher0, map_location=device)
            _validate_teacher_checkpoint(checkpoint, config=config, dataset_name=dataset_name)
            teacher0_history = checkpoint.get("history", [])
            teacher0_reused = True
        else:
            legacy_teacher0_checkpoint = _legacy_teacher0_checkpoint_path(config=config, dataset_name=dataset_name)
            if legacy_teacher0_checkpoint.exists():
                checkpoint = load_checkpoint(legacy_teacher0_checkpoint, teacher0, map_location=device)
                _validate_teacher_checkpoint(checkpoint, config=config, dataset_name=dataset_name)
                torch.save(checkpoint, paths.teacher0_checkpoint)
                teacher0_history = checkpoint.get("history", [])
                teacher0_reused = True
            else:
                teacher0_history = []
    else:
        teacher0_history = []

    if teacher0_reused:
        logger.info("Loaded Teacher0 checkpoint from %s", paths.teacher0_checkpoint)
    else:
        logger.info("Training Teacher0 model")
        pos_weight = compute_pos_weight(loaders.train_masks).to(device)
        teacher0, teacher0_history = train_teacher(
            model=teacher0,
            train_loader=loaders.train_loader,
            val_loader=loaders.val_loader,
            device=device,
            pos_weight=pos_weight,
            epochs=config.distillation.teacher_epochs,
            learning_rate=config.distillation.learning_rate,
            scheduler_factor=config.distillation.scheduler_factor,
            scheduler_patience=config.distillation.scheduler_patience,
            gradient_clip_norm=config.distillation.gradient_clip_norm,
        )
        save_checkpoint(
            paths.teacher0_checkpoint,
            teacher0,
            payload={
                "history": teacher0_history,
                "dataset_name": dataset_name,
                "model_stage": "teacher0",
                "config": config.to_dict(),
            },
        )

    logger.info("Fitting Calibrator0 from Teacher0 validation logits")
    teacher0_val_logits, val_masks_tensor = collect_logits_and_masks(teacher0, loaders.val_loader, device=device)
    calibrator0 = _make_calibrator(config)
    calibrator0.fit(teacher0_val_logits, val_masks_tensor)
    calibrator0_metrics = calibrator0.compute_method_metrics(teacher0_val_logits, val_masks_tensor)

    student1_reused = False
    student1 = get_model(config.model.name, config.model.input_channels, pretrained=config.model.pretrained).to(device)
    student1_reused, student1_history = _load_matching_checkpoint(
        path=paths.student1_checkpoint,
        model=student1,
        device=device,
        config=config,
        dataset_name=dataset_name,
        expected_stage="student1",
        expected_calibration_method=config.calibration.method,
    )
    if student1_reused:
        logger.info("Loaded Student1 checkpoint from %s", paths.student1_checkpoint)
    else:
        logger.info("Training Student1 from calibrated Teacher0 soft targets")
        student1, student1_history = train_student(
            model=student1,
            teacher=teacher0,
            calibrator=calibrator0,
            calib_method=config.calibration.method,
            train_loader=loaders.train_loader,
            val_loader=loaders.val_loader,
            device=device,
            epochs=config.distillation.student_epochs,
            learning_rate=config.distillation.learning_rate,
            scheduler_factor=config.distillation.scheduler_factor,
            scheduler_patience=config.distillation.scheduler_patience,
            gradient_clip_norm=config.distillation.gradient_clip_norm,
        )
        save_checkpoint(
            paths.student1_checkpoint,
            student1,
            payload={
                "history": student1_history,
                "dataset_name": dataset_name,
                "model_stage": "student1",
                "calibration_method": config.calibration.method,
                "config": config.to_dict(),
            },
        )

    logger.info("Fitting Calibrator1 from Student1 validation logits")
    student1_val_logits, val_masks_tensor = collect_logits_and_masks(student1, loaders.val_loader, device=device)
    calibrator1 = _make_calibrator(config)
    calibrator1.fit(student1_val_logits, val_masks_tensor)
    calibrator1_metrics = calibrator1.compute_method_metrics(student1_val_logits, val_masks_tensor)

    logger.info("Training Student2 with cascade method %s", config.cascade.method)
    student2 = get_model(config.model.name, config.model.input_channels, pretrained=config.model.pretrained).to(device)
    if config.cascade.method == "anchored_cascade":
        student2_stage = "student2_anchored"
        student2, student2_history = _train_student_with_anchored_targets(
            model=student2,
            teacher0=teacher0,
            student1=student1,
            calibrator0=calibrator0,
            calibrator1=calibrator1,
            calib_method=config.calibration.method,
            beta=config.cascade.beta,
            train_loader=loaders.train_loader,
            val_loader=loaders.val_loader,
            device=device,
            epochs=config.distillation.student_epochs,
            learning_rate=config.distillation.learning_rate,
            scheduler_factor=config.distillation.scheduler_factor,
            scheduler_patience=config.distillation.scheduler_patience,
            gradient_clip_norm=config.distillation.gradient_clip_norm,
        )
        student2_reused = False
    elif config.cascade.method == "monitored_cascade":
        student2_stage = "student2"
        student2_reused, student2_history = _load_matching_checkpoint(
            path=paths.student2_checkpoint,
            model=student2,
            device=device,
            config=config,
            dataset_name=dataset_name,
            expected_stage=student2_stage,
            expected_calibration_method=config.calibration.method,
        )
        if student2_reused:
            logger.info("Loaded Student2 checkpoint from %s", paths.student2_checkpoint)
        else:
            logger.info("Training Student2 from calibrated Student1 soft targets")
            student2, student2_history = train_student(
                model=student2,
                teacher=student1,
                calibrator=calibrator1,
                calib_method=config.calibration.method,
                train_loader=loaders.train_loader,
                val_loader=loaders.val_loader,
                device=device,
                epochs=config.distillation.student_epochs,
                learning_rate=config.distillation.learning_rate,
                scheduler_factor=config.distillation.scheduler_factor,
                scheduler_patience=config.distillation.scheduler_patience,
                gradient_clip_norm=config.distillation.gradient_clip_norm,
            )
    else:
        student2_stage = "student2_simple"
        student2_reused = False
        student2, student2_history = train_student(
            model=student2,
            teacher=student1,
            calibrator=calibrator1,
            calib_method=config.calibration.method,
            train_loader=loaders.train_loader,
            val_loader=loaders.val_loader,
            device=device,
            epochs=config.distillation.student_epochs,
            learning_rate=config.distillation.learning_rate,
            scheduler_factor=config.distillation.scheduler_factor,
            scheduler_patience=config.distillation.scheduler_patience,
            gradient_clip_norm=config.distillation.gradient_clip_norm,
        )
    if config.cascade.method == "anchored_cascade" or not student2_reused:
        student2_payload = {
            "history": student2_history,
            "dataset_name": dataset_name,
            "model_stage": student2_stage,
            "cascade_method": config.cascade.method,
            "calibration_method": config.calibration.method,
            "config": config.to_dict(),
        }
        if config.cascade.method == "anchored_cascade":
            student2_payload["beta"] = config.cascade.beta
        save_checkpoint(
            paths.student2_checkpoint,
            student2,
            payload=student2_payload,
        )

    teacher0_test_results = evaluate_model(
        teacher0,
        loaders.test_loader,
        model_name=f"teacher0_{dataset_name}",
        device=device,
        threshold=FIXED_EVALUATION_THRESHOLD,
        ece_bins=config.calibration.ece_bins,
        include_segmentation_metrics=True,
    )
    student1_test_results = evaluate_model(
        student1,
        loaders.test_loader,
        model_name=f"student1_{dataset_name}",
        device=device,
        threshold=FIXED_EVALUATION_THRESHOLD,
        ece_bins=config.calibration.ece_bins,
        include_segmentation_metrics=True,
    )
    student2_test_results = evaluate_model(
        student2,
        loaders.test_loader,
        model_name=f"student2_{dataset_name}",
        device=device,
        threshold=FIXED_EVALUATION_THRESHOLD,
        ece_bins=config.calibration.ece_bins,
        include_segmentation_metrics=True,
    )

    selected_stage = None
    if config.cascade.method == "monitored_cascade":
        teacher0_val_results = evaluate_model(
            teacher0,
            loaders.val_loader,
            model_name=f"teacher0_{dataset_name}_val",
            device=device,
            threshold=FIXED_EVALUATION_THRESHOLD,
            ece_bins=config.calibration.ece_bins,
            include_segmentation_metrics=True,
        )
        student1_val_results = evaluate_model(
            student1,
            loaders.val_loader,
            model_name=f"student1_{dataset_name}_val",
            device=device,
            threshold=FIXED_EVALUATION_THRESHOLD,
            ece_bins=config.calibration.ece_bins,
            include_segmentation_metrics=True,
        )
        student2_val_results = evaluate_model(
            student2,
            loaders.val_loader,
            model_name=f"student2_{dataset_name}_val",
            device=device,
            threshold=FIXED_EVALUATION_THRESHOLD,
            ece_bins=config.calibration.ece_bins,
            include_segmentation_metrics=True,
        )
        teacher0_score = _monitored_selection_score(
            teacher0_val_results,
            config.cascade.selection_metric,
            config.cascade.lambda_ece,
        )
        student1_score = _monitored_selection_score(
            student1_val_results,
            config.cascade.selection_metric,
            config.cascade.lambda_ece,
        )
        student2_score = _monitored_selection_score(
            student2_val_results,
            config.cascade.selection_metric,
            config.cascade.lambda_ece,
        )
        if student2_score > student1_score:
            selected_stage = "student2"
            selected_val_results = student2_val_results
            selected_test_results = student2_test_results
            selected_score = student2_score
        else:
            selected_stage = "student1"
            selected_val_results = student1_val_results
            selected_test_results = student1_test_results
            selected_score = student1_score
        logger.info(
            "Selected %s by validation %s score: student1=%s, student2=%s",
            selected_stage,
            config.cascade.selection_metric,
            student1_score,
            student2_score,
        )
        metric_rows = [
            _monitored_metric_row(
                dataset_name,
                "teacher0",
                config.calibration.method,
                config.cascade.selection_metric,
                config.cascade.lambda_ece,
                "",
                teacher0_score,
                teacher0_val_results,
                teacher0_test_results,
            ),
            _monitored_metric_row(
                dataset_name,
                "student1",
                config.calibration.method,
                config.cascade.selection_metric,
                config.cascade.lambda_ece,
                "",
                student1_score,
                student1_val_results,
                student1_test_results,
            ),
            _monitored_metric_row(
                dataset_name,
                "student2",
                config.calibration.method,
                config.cascade.selection_metric,
                config.cascade.lambda_ece,
                "",
                student2_score,
                student2_val_results,
                student2_test_results,
            ),
            _monitored_metric_row(
                dataset_name,
                "selected_final",
                config.calibration.method,
                config.cascade.selection_metric,
                config.cascade.lambda_ece,
                selected_stage,
                selected_score,
                selected_val_results,
                selected_test_results,
            ),
        ]
    else:
        teacher0_val_results = None
        student1_val_results = None
        student2_val_results = None
        selected_val_results = None
        selected_test_results = None
        metric_rows = [
            _metric_row(
                dataset_name,
                "teacher0",
                config.cascade.method,
                config.calibration.method,
                config.cascade.beta,
                teacher0_test_results,
            ),
            _metric_row(
                dataset_name,
                "student1",
                config.cascade.method,
                config.calibration.method,
                config.cascade.beta,
                student1_test_results,
            ),
            _metric_row(
                dataset_name,
                student2_stage,
                config.cascade.method,
                config.calibration.method,
                config.cascade.beta,
                student2_test_results,
            ),
        ]
    artifacts = {
        "split_file": str(paths.split_json),
        "teacher0_checkpoint": str(paths.teacher0_checkpoint),
        "student1_checkpoint": str(paths.student1_checkpoint),
        "student2_checkpoint": str(paths.student2_checkpoint),
        "calibrator0_summary": str(paths.calibrator0_json),
        "calibrator1_summary": str(paths.calibrator1_json),
        "config": str(paths.config_json),
        "metrics_json": str(paths.result_json),
        "metrics_csv": str(paths.result_csv),
        "log_file": str(paths.log_file),
    }

    save_json(paths.config_json, config.to_dict())
    save_json(
        paths.train_log_json,
        {
            "teacher0_history": teacher0_history,
            "student1_history": student1_history,
            "student2_history": student2_history,
        },
    )
    save_json(paths.calibrator0_json, {"summary": calibrator0.summary(), "validation_metrics": calibrator0_metrics})
    save_json(paths.calibrator1_json, {"summary": calibrator1.summary(), "validation_metrics": calibrator1_metrics})
    save_json(
        paths.result_json,
        {
            "dataset": dataset_name,
            "cascade_method": config.cascade.method,
            "calibration_method": config.calibration.method,
            "beta": config.cascade.beta if config.cascade.method == "anchored_cascade" else None,
            "evaluation_threshold": FIXED_EVALUATION_THRESHOLD,
            "student_weighting": "uniform",
            "student_supervision": "soft_only",
            "split_reused": loaders.split_reused,
            "teacher0_reused": teacher0_reused,
            "student1_reused": student1_reused,
            "student2_reused": student2_reused,
            "selection_metric": config.cascade.selection_metric,
            "lambda_ece": config.cascade.lambda_ece,
            "selected_stage": selected_stage,
            "metrics": metric_rows,
            "artifacts": artifacts,
            "stage_results": {
                "teacher0": _strip_prediction_arrays(teacher0_test_results),
                "student1": _strip_prediction_arrays(student1_test_results),
                "student2": _strip_prediction_arrays(student2_test_results),
            },
            "validation_stage_results": (
                {
                    "teacher0": _strip_prediction_arrays(teacher0_val_results),
                    "student1": _strip_prediction_arrays(student1_val_results),
                    "student2": _strip_prediction_arrays(student2_val_results),
                    "selected_final": _strip_prediction_arrays(selected_val_results),
                }
                if config.cascade.method == "monitored_cascade"
                else None
            ),
            "selected_final_test_results": (
                _strip_prediction_arrays(selected_test_results) if config.cascade.method == "monitored_cascade" else None
            ),
        },
    )
    if config.cascade.method == "monitored_cascade":
        _write_monitored_metrics_csv(paths.result_csv, metric_rows)
    else:
        _write_stage_metrics_csv(paths.result_csv, metric_rows)

    logger.info("Finished cascade pipeline for %s", dataset_name)
    del teacher0
    del student1
    del student2
    torch.cuda.empty_cache()
    gc.collect()
    return {
        "dataset": dataset_name,
        "metrics": metric_rows,
        "paths": {key: str(value) for key, value in asdict(paths).items()},
        "artifacts": artifacts,
        "calibrator0_validation_metrics": calibrator0_metrics,
        "calibrator1_validation_metrics": calibrator1_metrics,
    }


def run_cascade_experiment(config: ExperimentConfig, run_name_prefix: str | None = None) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for dataset_name in config.dataset.dataset_names:
        dataset_run_name = None if run_name_prefix is None else f"{run_name_prefix}_{dataset_name}"
        results.append(run_single_dataset_cascade(config=config, dataset_name=dataset_name, run_name=dataset_run_name))
    return results
