from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import csv
import gc

import torch
from torch.utils.data import DataLoader

from .calibration import EnsembleCalibrator
from .config import ExperimentConfig, format_experiment_config
from .data import GreenDataset, get_or_create_split, load_specific_datasets, print_datasets_info, subset_by_indices
from .evaluate import evaluate_model
from .models import get_model
from .train import compute_pos_weight, load_checkpoint, save_checkpoint, train_student, train_teacher
from .utils import ensure_dir, get_timestamp, save_json, seed_everything, setup_logger


FIXED_EVALUATION_THRESHOLD = 0.5


@dataclass
class RunPaths:
    run_dir: Path
    result_json: Path
    result_csv: Path
    config_json: Path
    split_json: Path
    teacher_checkpoint: Path
    student_checkpoint: Path
    train_log_json: Path
    calibrator_json: Path
    log_file: Path


def build_run_paths(config: ExperimentConfig, dataset_name: str, run_name: str | None = None) -> RunPaths:
    suffix = run_name or f"{config.output.experiment_name}_{dataset_name}_{get_timestamp()}"
    run_dir = ensure_dir(Path(config.output.results_dir) / suffix)
    checkpoint_dir = ensure_dir(Path(config.output.checkpoints_dir))
    split_dir = ensure_dir(Path(config.output.splits_dir))
    log_dir = ensure_dir(Path(config.output.logs_dir))
    return RunPaths(
        run_dir=run_dir,
        result_json=run_dir / "metrics.json",
        result_csv=run_dir / "metrics.csv",
        config_json=run_dir / "config.json",
        split_json=split_dir / f"{dataset_name}_seed{config.runtime.seed}.json",
        teacher_checkpoint=checkpoint_dir
        / f"teacher_{dataset_name}_{config.model.name}_c{config.model.input_channels}_seed{config.runtime.seed}.pt",
        student_checkpoint=checkpoint_dir
        / (
            f"student_{dataset_name}_{config.model.name}_{config.calibration.method}"
            f"_c{config.model.input_channels}_seed{config.runtime.seed}.pt"
        ),
        train_log_json=run_dir / "training_logs.json",
        calibrator_json=run_dir / "calibrator.json",
        log_file=log_dir / f"{suffix}.log",
    )


def collect_logits_and_masks(model: torch.nn.Module, loader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits_list: list[torch.Tensor] = []
    masks_list: list[torch.Tensor] = []
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            logits = model(images).cpu()
            if logits.shape != masks.shape:
                masks = torch.nn.functional.interpolate(masks, size=logits.shape[-2:], mode="nearest")
            logits_list.append(logits)
            masks_list.append(masks.cpu())
    return torch.cat(logits_list, dim=0), torch.cat(masks_list, dim=0)


def _strip_prediction_arrays(results: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in results.items() if key not in {"y_true", "y_probs"}}


def _validate_teacher_checkpoint(checkpoint: dict[str, Any], config: ExperimentConfig, dataset_name: str) -> None:
    checkpoint_dataset = checkpoint.get("dataset_name")
    if checkpoint_dataset is not None and checkpoint_dataset != dataset_name:
        raise ValueError(
            f"Teacher checkpoint dataset mismatch: expected {dataset_name}, found {checkpoint_dataset}"
        )

    checkpoint_config = checkpoint.get("config", {})
    model_name = checkpoint_config.get("model", {}).get("name")
    input_channels = checkpoint_config.get("model", {}).get("input_channels")
    if model_name is not None and model_name != config.model.name:
        raise ValueError(
            f"Teacher checkpoint model mismatch: expected {config.model.name}, found {model_name}"
        )
    if input_channels is not None and input_channels != config.model.input_channels:
        raise ValueError(
            f"Teacher checkpoint channel mismatch: expected {config.model.input_channels}, found {input_channels}"
        )


def _write_metrics_csv(path: Path, metrics: dict[str, Any]) -> None:
    scalar_items = {key: value for key, value in metrics.items() if not isinstance(value, (list, dict))}
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scalar_items.keys()))
        writer.writeheader()
        writer.writerow(scalar_items)


def run_single_dataset_pipeline(
    config: ExperimentConfig,
    dataset_name: str,
    run_name: str | None = None,
) -> dict[str, Any]:
    seed_everything(config.runtime.seed, deterministic=config.runtime.deterministic)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if config.runtime.device == "auto"
        else torch.device(config.runtime.device)
    )
    paths = build_run_paths(config=config, dataset_name=dataset_name, run_name=run_name)
    logger = setup_logger(f"pipeline_{dataset_name}_{paths.run_dir.name}", paths.log_file)
    logger.info("Starting dataset pipeline for %s", dataset_name)
    logger.info(format_experiment_config(config))

    images, masks, info = load_specific_datasets(
        base_path=config.dataset.base_path,
        dataset_names=[dataset_name],
        binarize=config.dataset.binarize_masks,
        max_channels=config.dataset.max_channels,
    )
    print_datasets_info(info, len(images), len(masks))

    split_exists_before = paths.split_json.exists()
    split = get_or_create_split(
        path=paths.split_json,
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

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.distillation.batch_size,
        shuffle=True,
        num_workers=config.runtime.num_workers,
        pin_memory=config.runtime.pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.distillation.batch_size,
        shuffle=False,
        num_workers=config.runtime.num_workers,
        pin_memory=config.runtime.pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.distillation.batch_size,
        shuffle=False,
        num_workers=config.runtime.num_workers,
        pin_memory=config.runtime.pin_memory,
    )

    teacher_reused = False
    teacher = get_model(config.model.name, config.model.input_channels, pretrained=config.model.pretrained).to(device)
    if config.runtime.reuse_teacher_checkpoint and paths.teacher_checkpoint.exists():
        logger.info("Loading saved teacher checkpoint from %s", paths.teacher_checkpoint)
        checkpoint = load_checkpoint(paths.teacher_checkpoint, teacher, map_location=device)
        _validate_teacher_checkpoint(checkpoint, config=config, dataset_name=dataset_name)
        teacher_history = checkpoint.get("history", [])
        teacher_reused = True
    else:
        logger.info("Training teacher model")
        pos_weight = compute_pos_weight(train_masks).to(device)
        teacher, teacher_history = train_teacher(
            model=teacher,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            pos_weight=pos_weight,
            epochs=config.distillation.teacher_epochs,
            learning_rate=config.distillation.learning_rate,
            scheduler_factor=config.distillation.scheduler_factor,
            scheduler_patience=config.distillation.scheduler_patience,
            gradient_clip_norm=config.distillation.gradient_clip_norm,
        )
        save_checkpoint(
            paths.teacher_checkpoint,
            teacher,
            payload={
                "history": teacher_history,
                "dataset_name": dataset_name,
                "config": config.to_dict(),
            },
        )

    val_logits, val_masks_tensor = collect_logits_and_masks(teacher, val_loader, device=device)
    calibrator = EnsembleCalibrator(
        max_calibration_samples=config.calibration.max_calibration_samples,
        temperature_min=config.calibration.temperature_min,
        temperature_max=config.calibration.temperature_max,
        temperature_steps=config.calibration.temperature_steps,
        ece_bins=config.calibration.ece_bins,
    )
    calibrator.fit(val_logits, val_masks_tensor)
    calibrator_metrics = calibrator.compute_method_metrics(val_logits, val_masks_tensor)

    student = get_model(config.model.name, config.model.input_channels, pretrained=config.model.pretrained).to(device)
    student, student_history = train_student(
        model=student,
        teacher=teacher,
        calibrator=calibrator,
        calib_method=config.calibration.method,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=config.distillation.student_epochs,
        learning_rate=config.distillation.learning_rate,
        scheduler_factor=config.distillation.scheduler_factor,
        scheduler_patience=config.distillation.scheduler_patience,
        gradient_clip_norm=config.distillation.gradient_clip_norm,
        weight_mode=config.distillation.weight_mode,
    )
    save_checkpoint(
        paths.student_checkpoint,
        student,
        payload={
            "history": student_history,
            "dataset_name": dataset_name,
            "config": config.to_dict(),
        },
    )

    threshold = FIXED_EVALUATION_THRESHOLD
    best_val_iou = None

    teacher_results = evaluate_model(
        teacher,
        test_loader,
        model_name=f"teacher_{dataset_name}",
        device=device,
        threshold=FIXED_EVALUATION_THRESHOLD,
        ece_bins=config.calibration.ece_bins,
        include_segmentation_metrics=True,
    )
    student_results = evaluate_model(
        student,
        test_loader,
        model_name=f"student_{dataset_name}",
        device=device,
        threshold=threshold,
        ece_bins=config.calibration.ece_bins,
        include_segmentation_metrics=True,
    )

    metrics = {
        "dataset": dataset_name,
        "run_name": paths.run_dir.name,
        "calibration_method": config.calibration.method,
        "teacher_threshold": FIXED_EVALUATION_THRESHOLD,
        "student_threshold": threshold,
        "best_val_iou_for_threshold": best_val_iou,
        "teacher_iou": teacher_results["iou"],
        "student_iou": student_results["iou"],
        "delta_iou": student_results["iou"] - teacher_results["iou"],
        "teacher_ece": teacher_results["ece"],
        "student_ece": student_results["ece"],
        "delta_ece": student_results["ece"] - teacher_results["ece"],
        "teacher_brier": teacher_results["brier"],
        "student_brier": student_results["brier"],
        "delta_brier": student_results["brier"] - teacher_results["brier"],
        "teacher_llm": teacher_results["llm"],
        "student_llm": student_results["llm"],
        "teacher_auroc": teacher_results["auroc"],
        "student_auroc": student_results["auroc"],
        "teacher_accuracy": teacher_results["accuracy"],
        "student_accuracy": student_results["accuracy"],
        "teacher_f1": teacher_results.get("f1"),
        "student_f1": student_results.get("f1"),
        "teacher_false_positive_rate": teacher_results.get("false_positive_rate"),
        "student_false_positive_rate": student_results.get("false_positive_rate"),
        "teacher_checkpoint": str(paths.teacher_checkpoint),
        "student_checkpoint": str(paths.student_checkpoint),
        "split_file": str(paths.split_json),
        "split_reused": split_exists_before,
        "teacher_reused": teacher_reused,
    }

    save_json(paths.config_json, config.to_dict())
    save_json(paths.split_json, split.to_dict())
    save_json(
        paths.train_log_json,
        {
            "teacher_history": teacher_history,
            "student_history": student_history,
        },
    )
    save_json(paths.calibrator_json, {"summary": calibrator.summary(), "validation_metrics": calibrator_metrics})
    save_json(
        paths.result_json,
        {
            "metrics": metrics,
            "teacher_results": _strip_prediction_arrays(teacher_results),
            "student_results": _strip_prediction_arrays(student_results),
        },
    )
    _write_metrics_csv(paths.result_csv, metrics)

    logger.info("Finished dataset pipeline for %s", dataset_name)
    del teacher
    del student
    torch.cuda.empty_cache()
    gc.collect()
    return {
        "metrics": metrics,
        "paths": {key: str(value) for key, value in asdict(paths).items()},
        "calibrator_validation_metrics": calibrator_metrics,
    }


def run_experiment(config: ExperimentConfig, run_name_prefix: str | None = None) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for dataset_name in config.dataset.dataset_names:
        dataset_run_name = None if run_name_prefix is None else f"{run_name_prefix}_{dataset_name}"
        results.append(run_single_dataset_pipeline(config=config, dataset_name=dataset_name, run_name=dataset_run_name))
    return results
