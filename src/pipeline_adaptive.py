from __future__ import annotations

import csv
import gc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .calibration import EnsembleCalibrator
from .config import ExperimentConfig, format_experiment_config
from .data import GreenDataset, SoftLabelDataset, get_or_create_split, load_specific_datasets, print_datasets_info, subset_by_indices
from .evaluate import evaluate_model, probability_metrics
from .models import get_model
from .pipeline import FIXED_EVALUATION_THRESHOLD, _validate_teacher_checkpoint
from .soft_label_gen import generate_soft_labels, load_soft_labels, save_soft_labels
from .train import compute_pos_weight, load_checkpoint, save_checkpoint, train_teacher, train_with_soft_labels
from .utils import ensure_dir, get_timestamp, resolve_device, save_json, seed_everything, setup_logger


@dataclass
class AdaptiveRunPaths:
    run_dir: Path
    result_json: Path
    result_csv: Path
    config_json: Path
    split_json: Path
    teacher_checkpoint: Path
    student_checkpoint: Path
    train_log_json: Path
    calibrator_json: Path
    student_calibrator_json: Path
    soft_labels_path: Path
    log_file: Path


def _alpha_tag(alpha_fg: float, alpha_bg: float) -> str:
    return f"afg{alpha_fg:.2f}_abg{alpha_bg:.2f}".replace(".", "p")


def build_adaptive_run_paths(
    config: ExperimentConfig,
    dataset_name: str,
    alpha_fg: float,
    alpha_bg: float,
    run_name: str | None = None,
    calib_method_override: str | None = None,
) -> AdaptiveRunPaths:
    tag = _alpha_tag(alpha_fg, alpha_bg)
    calib = calib_method_override or config.adaptive_smoothing.calibrator_method
    if run_name:
        suffix = f"{run_name}_{calib}" if calib_method_override else run_name
    else:
        suffix = f"{config.output.experiment_name}_{dataset_name}_{tag}_{get_timestamp()}"
    run_dir = ensure_dir(Path(config.output.results_dir) / suffix)
    checkpoint_dir = ensure_dir(Path(config.output.checkpoints_dir))
    split_dir = ensure_dir(Path(config.output.splits_dir))
    soft_labels_dir = ensure_dir(Path(config.adaptive_smoothing.soft_labels_dir))
    log_dir = ensure_dir(Path(config.output.logs_dir))
    ch = config.model.input_channels
    seed = config.runtime.seed
    mdl = config.model.name
    return AdaptiveRunPaths(
        run_dir=run_dir,
        result_json=run_dir / "metrics.json",
        result_csv=run_dir / "metrics.csv",
        config_json=run_dir / "config.json",
        split_json=split_dir / f"{dataset_name}_seed{seed}.json",
        teacher_checkpoint=checkpoint_dir / f"teacher_{dataset_name}_{mdl}_c{ch}_seed{seed}.pt",
        student_checkpoint=checkpoint_dir / f"adaptive_{dataset_name}_{mdl}_{calib}_{tag}_c{ch}_seed{seed}.pt",
        train_log_json=run_dir / "training_logs.json",
        calibrator_json=run_dir / "calibrator.json",
        student_calibrator_json=run_dir / "student_calibrator.json",
        soft_labels_path=soft_labels_dir / f"{dataset_name}_{mdl}_{calib}_c{ch}_seed{seed}.npy",
        log_file=log_dir / f"{suffix}.log",
    )


def _collect_logits_and_masks(
    model: torch.nn.Module, loader, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits_list: list[torch.Tensor] = []
    masks_list: list[torch.Tensor] = []
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            logits = model(images).cpu()
            if logits.shape != masks.shape:
                masks = F.interpolate(masks, size=logits.shape[-2:], mode="nearest")
            logits_list.append(logits)
            masks_list.append(masks.cpu())
    return torch.cat(logits_list, dim=0), torch.cat(masks_list, dim=0)


def _strip_prediction_arrays(results: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in results.items() if k not in {"y_true", "y_probs"}}


def _write_metrics_csv(path: Path, metrics: dict[str, Any]) -> None:
    scalar_items = {k: v for k, v in metrics.items() if not isinstance(v, (list, dict))}
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scalar_items.keys()))
        writer.writeheader()
        writer.writerow(scalar_items)


def run_adaptive_smoothing_pipeline(
    config: ExperimentConfig,
    dataset_name: str,
    alpha_fg: float,
    alpha_bg: float,
    run_name: str | None = None,
    no_calibration: bool = False,
    calibrator_override: str | None = None,
    calibrate_student: bool = False,
    student_calibrator_method: str | None = None,
) -> dict[str, Any]:
    seed_everything(config.runtime.seed, deterministic=config.runtime.deterministic)
    device = resolve_device(config.runtime.device)
    if no_calibration:
        effective_calib = "raw"
    elif calibrator_override:
        effective_calib = calibrator_override
    else:
        effective_calib = config.adaptive_smoothing.calibrator_method
    paths = build_adaptive_run_paths(
        config, dataset_name, alpha_fg, alpha_bg, run_name,
        calib_method_override=effective_calib,
    )
    logger = setup_logger(f"adaptive_{dataset_name}_{paths.run_dir.name}", paths.log_file)
    logger.info(
        "Starting adaptive smoothing pipeline — dataset=%s alpha_fg=%.3f alpha_bg=%.3f",
        dataset_name, alpha_fg, alpha_bg,
    )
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
    val_images   = subset_by_indices(images, split.val_indices)
    test_images  = subset_by_indices(images, split.test_indices)
    train_masks  = subset_by_indices(masks, split.train_indices)
    val_masks    = subset_by_indices(masks, split.val_indices)
    test_masks   = subset_by_indices(masks, split.test_indices)

    _ds = dict(max_channels=config.dataset.max_channels, img_size=config.dataset.image_size)
    _dl = dict(
        batch_size=config.distillation.batch_size,
        num_workers=config.runtime.num_workers,
        pin_memory=config.runtime.pin_memory,
    )

    val_dataset  = GreenDataset(val_images,  val_masks,  augment=False, **_ds)
    test_dataset = GreenDataset(test_images, test_masks, augment=False, **_ds)
    val_loader   = DataLoader(val_dataset,  shuffle=False, **_dl)
    test_loader  = DataLoader(test_dataset, shuffle=False, **_dl)

    teacher_reused = False
    teacher_history: list[dict] = []
    teacher = get_model(
        config.model.name, config.model.input_channels, pretrained=config.model.pretrained
    ).to(device)

    if config.runtime.reuse_teacher_checkpoint and paths.teacher_checkpoint.exists():
        logger.info("Loading teacher checkpoint from %s", paths.teacher_checkpoint)
        checkpoint = load_checkpoint(paths.teacher_checkpoint, teacher, map_location=device)
        _validate_teacher_checkpoint(checkpoint, config=config, dataset_name=dataset_name)
        teacher_history = checkpoint.get("history", [])
        teacher_reused = True
    else:
        logger.info("Training teacher model")
        train_dataset_hard = GreenDataset(train_images, train_masks, augment=True, **_ds)
        train_loader_hard = DataLoader(train_dataset_hard, shuffle=True, **_dl)
        pos_weight = compute_pos_weight(train_masks).to(device)
        teacher, teacher_history = train_teacher(
            model=teacher,
            train_loader=train_loader_hard,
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

    val_logits, val_masks_tensor = _collect_logits_and_masks(teacher, val_loader, device=device)
    calibrator = EnsembleCalibrator(
        max_calibration_samples=config.calibration.max_calibration_samples,
        temperature_min=config.calibration.temperature_min,
        temperature_max=config.calibration.temperature_max,
        temperature_steps=config.calibration.temperature_steps,
        ece_bins=config.calibration.ece_bins,
    )
    if no_calibration:
        logger.info("Skipping calibration — using raw teacher probabilities (sigmoid only)")
        calibrator_metrics: dict[str, Any] = {}
    else:
        calibrator.fit(val_logits, val_masks_tensor)
        calibrator_metrics = calibrator.compute_method_metrics(val_logits, val_masks_tensor)

    calib_method = effective_calib
    if paths.soft_labels_path.exists() and config.adaptive_smoothing.reuse_soft_labels:
        logger.info("Loading soft labels from %s", paths.soft_labels_path)
        soft_labels = load_soft_labels(paths.soft_labels_path)
        if len(soft_labels) != len(train_images):
            raise ValueError(
                f"Soft labels file has {len(soft_labels)} samples but training set has "
                f"{len(train_images)}. Delete {paths.soft_labels_path} to regenerate."
            )
    else:
        logger.info(
            "Generating soft labels for %d training samples using %s calibrator",
            len(train_images), calib_method,
        )
        train_dataset_no_aug = GreenDataset(train_images, train_masks, augment=False, **_ds)
        soft_labels = generate_soft_labels(
            teacher=teacher,
            calibrator=calibrator,
            calib_method=calib_method,
            train_dataset=train_dataset_no_aug,
            device=device,
            batch_size=config.distillation.batch_size,
            num_workers=config.runtime.num_workers,
            pin_memory=config.runtime.pin_memory,
        )
        save_soft_labels(paths.soft_labels_path, soft_labels)
        logger.info("Saved soft labels to %s", paths.soft_labels_path)

    train_dataset_soft = SoftLabelDataset(
        images=train_images,
        masks=train_masks,
        soft_labels=soft_labels,
        alpha_fg=alpha_fg,
        alpha_bg=alpha_bg,
        augment=True,
        **_ds,
    )
    train_loader_soft = DataLoader(train_dataset_soft, shuffle=True, **_dl)

    student = get_model(
        config.model.name, config.model.input_channels, pretrained=config.model.pretrained
    ).to(device)
    student, student_history = train_with_soft_labels(
        model=student,
        train_loader=train_loader_soft,
        val_loader=val_loader,
        device=device,
        epochs=config.distillation.student_epochs,
        learning_rate=config.distillation.learning_rate,
        scheduler_factor=config.distillation.scheduler_factor,
        scheduler_patience=config.distillation.scheduler_patience,
        gradient_clip_norm=config.distillation.gradient_clip_norm,
    )
    save_checkpoint(
        paths.student_checkpoint,
        student,
        payload={
            "history": student_history,
            "dataset_name": dataset_name,
            "alpha_fg": alpha_fg,
            "alpha_bg": alpha_bg,
            "calibrator_method": calib_method,
            "config": config.to_dict(),
        },
    )

    teacher_results = evaluate_model(
        teacher, test_loader,
        model_name=f"teacher_{dataset_name}",
        device=device,
        threshold=FIXED_EVALUATION_THRESHOLD,
        ece_bins=config.calibration.ece_bins,
        include_segmentation_metrics=True,
    )
    student_results = evaluate_model(
        student, test_loader,
        model_name=f"adaptive_student_{dataset_name}",
        device=device,
        threshold=FIXED_EVALUATION_THRESHOLD,
        ece_bins=config.calibration.ece_bins,
        include_segmentation_metrics=True,
    )

    student_calib_results: dict[str, Any] = {}
    student_calibrator_obj: EnsembleCalibrator | None = None
    student_calibrator_metrics_val: dict[str, Any] = {}

    if calibrate_student:
        effective_student_calib = (student_calibrator_method or config.adaptive_smoothing.output_calibrator)
        logger.info("Calibrating student on validation set using %s", effective_student_calib)
        student_val_logits, _ = _collect_logits_and_masks(student, val_loader, device=device)
        student_calibrator_obj = EnsembleCalibrator(
            max_calibration_samples=config.calibration.max_calibration_samples,
            temperature_min=config.calibration.temperature_min,
            temperature_max=config.calibration.temperature_max,
            temperature_steps=config.calibration.temperature_steps,
            ece_bins=config.calibration.ece_bins,
        )
        student_calibrator_obj.fit(student_val_logits, val_masks_tensor)
        student_calibrator_metrics_val = student_calibrator_obj.compute_method_metrics(
            student_val_logits, val_masks_tensor
        )
        student_test_logits, test_masks_tensor = _collect_logits_and_masks(
            student, test_loader, device=device
        )
        calib_probs_np = (
            student_calibrator_obj.predict_single(student_test_logits, method=effective_student_calib)
            .detach().cpu().numpy()
        )
        student_calib_results = probability_metrics(
            calib_probs_np,
            test_masks_tensor.numpy(),
            model_name=f"adaptive_student_calib_{dataset_name}",
            threshold=FIXED_EVALUATION_THRESHOLD,
            ece_bins=config.calibration.ece_bins,
            include_segmentation_metrics=True,
        )
        logger.info(
            "Student calibrated — iou=%.4f  ece=%.4f",
            student_calib_results["iou"],
            student_calib_results["ece"],
        )

    metrics: dict[str, Any] = {
        "dataset": dataset_name,
        "run_name": paths.run_dir.name,
        "alpha_fg": alpha_fg,
        "alpha_bg": alpha_bg,
        "calibrator_method": calib_method,
        "threshold": FIXED_EVALUATION_THRESHOLD,
        "teacher_iou": teacher_results["iou"],
        "student_iou": student_results["iou"],
        "delta_iou": student_results["iou"] - teacher_results["iou"],
        "teacher_ece": teacher_results["ece"],
        "student_ece": student_results["ece"],
        "delta_ece": student_results["ece"] - teacher_results["ece"],
        "teacher_brier": teacher_results["brier"],
        "student_brier": student_results["brier"],
        "delta_brier": student_results["brier"] - teacher_results["brier"],
        "teacher_f1": teacher_results.get("f1"),
        "student_f1": student_results.get("f1"),
        "teacher_false_positive_rate": teacher_results.get("false_positive_rate"),
        "student_false_positive_rate": student_results.get("false_positive_rate"),
        "teacher_auroc": teacher_results["auroc"],
        "student_auroc": student_results["auroc"],
    }
    if calibrate_student and student_calib_results:
        metrics.update({
            "student_calib_iou": student_calib_results["iou"],
            "student_calib_ece": student_calib_results["ece"],
            "student_calib_brier": student_calib_results["brier"],
            "student_calib_f1": student_calib_results.get("f1"),
            "student_calib_false_positive_rate": student_calib_results.get("false_positive_rate"),
            "student_calib_auroc": student_calib_results["auroc"],
        })
    metrics.update({
        "split_reused": split_exists_before,
        "teacher_reused": teacher_reused,
        "teacher_checkpoint": str(paths.teacher_checkpoint),
        "student_checkpoint": str(paths.student_checkpoint),
        "soft_labels_path": str(paths.soft_labels_path),
        "split_file": str(paths.split_json),
    })

    save_json(paths.config_json, config.to_dict())
    save_json(paths.split_json, split.to_dict())
    save_json(
        paths.train_log_json,
        {"teacher_history": teacher_history, "student_history": student_history},
    )
    save_json(
        paths.calibrator_json,
        {"summary": calibrator.summary(), "validation_metrics": calibrator_metrics},
    )
    if calibrate_student and student_calibrator_obj is not None:
        save_json(
            paths.student_calibrator_json,
            {
                "summary": student_calibrator_obj.summary(),
                "validation_metrics": student_calibrator_metrics_val,
            },
        )
    result_payload: dict[str, Any] = {
        "metrics": metrics,
        "teacher_results": _strip_prediction_arrays(teacher_results),
        "student_results": _strip_prediction_arrays(student_results),
    }
    if calibrate_student and student_calib_results:
        result_payload["student_calib_results"] = _strip_prediction_arrays(student_calib_results)
    save_json(paths.result_json, result_payload)
    _write_metrics_csv(paths.result_csv, metrics)

    logger.info(
        "Finished — dataset=%s alpha_fg=%.3f alpha_bg=%.3f  student_iou=%.4f",
        dataset_name, alpha_fg, alpha_bg, student_results["iou"],
    )
    del teacher
    del student
    torch.cuda.empty_cache()
    gc.collect()
    return {
        "metrics": metrics,
        "paths": {k: str(v) for k, v in asdict(paths).items()},
        "calibrator_validation_metrics": calibrator_metrics,
    }


def run_adaptive_smoothing_experiment(
    config: ExperimentConfig,
    alpha_fg: float,
    alpha_bg: float,
    run_name_prefix: str | None = None,
    no_calibration: bool = False,
    calibrator_override: str | None = None,
    calibrate_student: bool = False,
    student_calibrator_method: str | None = None,
) -> list[dict[str, Any]]:
    results = []
    for dataset_name in config.dataset.dataset_names:
        tag = _alpha_tag(alpha_fg, alpha_bg)
        run_name = None if run_name_prefix is None else f"{run_name_prefix}_{dataset_name}_{tag}"
        results.append(
            run_adaptive_smoothing_pipeline(
                config=config,
                dataset_name=dataset_name,
                alpha_fg=alpha_fg,
                alpha_bg=alpha_bg,
                run_name=run_name,
                no_calibration=no_calibration,
                calibrator_override=calibrator_override,
                calibrate_student=calibrate_student,
                student_calibrator_method=student_calibrator_method,
            )
        )
    return results
