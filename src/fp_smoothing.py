from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import csv
import gc

import torch
from torch.utils.data import DataLoader

from .calibration import ACTIVE_CALIBRATION_METHODS, EnsembleCalibrator
from .config import ExperimentConfig, format_experiment_config
from .data import GreenDataset, get_or_create_split, load_specific_datasets, print_datasets_info, subset_by_indices
from .evaluate import evaluate_model, probability_metrics
from .models import get_model
from .pipeline import FIXED_EVALUATION_THRESHOLD, _strip_prediction_arrays, _validate_teacher_checkpoint, collect_logits_and_masks
from .train import (
    compute_pos_weight,
    load_checkpoint,
    save_checkpoint,
    train_student,
    train_student_with_fp_smoothing,
    train_teacher,
)
from .utils import ensure_dir, get_timestamp, save_json, seed_everything, setup_logger


FP_SMOOTHING_SELECTION_METRICS = ["f1", "iou"]


@dataclass
class FPSmoothingPaths:
    run_dir: Path
    result_json: Path
    result_csv: Path
    config_json: Path
    split_json: Path
    teacher_checkpoint: Path
    normal_student_checkpoint: Path
    fp_smoothing_student_checkpoint: Path
    train_log_json: Path
    calibrator_json: Path
    log_file: Path


def _number_label(value: float) -> str:
    return f"{value:g}"


def _candidate_checkpoint_path(
    config: ExperimentConfig,
    dataset_name: str,
    fp_threshold: float,
    smoothing_alpha: float,
) -> Path:
    checkpoint_dir = ensure_dir(Path(config.output.checkpoints_dir))
    channel_seed = f"c{config.model.input_channels}_seed{config.runtime.seed}"
    model_id = f"{dataset_name}_{config.model.name}"
    threshold_label = _number_label(fp_threshold)
    alpha_label = _number_label(smoothing_alpha)
    return checkpoint_dir / (
        f"student_{model_id}_{config.calibration.method}_fp_smoothing"
        f"_thr{threshold_label}_alpha{alpha_label}_{channel_seed}.pt"
    )


def build_fp_smoothing_paths(
    config: ExperimentConfig,
    dataset_name: str,
    run_name: str | None = None,
) -> FPSmoothingPaths:
    suffix = run_name or f"fp_smoothing_{dataset_name}_{get_timestamp()}"
    run_dir = ensure_dir(Path(config.output.results_dir) / suffix)
    checkpoint_dir = ensure_dir(Path(config.output.checkpoints_dir))
    split_dir = ensure_dir(Path(config.output.splits_dir))
    log_dir = ensure_dir(Path(config.output.logs_dir))
    channel_seed = f"c{config.model.input_channels}_seed{config.runtime.seed}"
    model_id = f"{dataset_name}_{config.model.name}"
    return FPSmoothingPaths(
        run_dir=run_dir,
        result_json=run_dir / "metrics.json",
        result_csv=run_dir / "metrics.csv",
        config_json=run_dir / "config.json",
        split_json=split_dir / f"{dataset_name}_seed{config.runtime.seed}.json",
        teacher_checkpoint=checkpoint_dir / f"teacher_{model_id}_{channel_seed}.pt",
        normal_student_checkpoint=checkpoint_dir
        / f"student_{model_id}_{config.calibration.method}_normal_{channel_seed}.pt",
        fp_smoothing_student_checkpoint=_candidate_checkpoint_path(
            config,
            dataset_name,
            config.fp_smoothing.fp_threshold,
            config.fp_smoothing.smoothing_alpha,
        ),
        train_log_json=run_dir / "training_logs.json",
        calibrator_json=run_dir / "calibrator.json",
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


def _evaluate_calibrated_teacher(
    teacher: torch.nn.Module,
    calibrator: EnsembleCalibrator,
    calib_method: str,
    loader,
    dataset_name: str,
    device: torch.device,
    ece_bins: int,
) -> dict[str, Any]:
    logits, masks = collect_logits_and_masks(teacher, loader, device=device)
    probs = calibrator.predict_single(logits.to(device), method=calib_method).detach().cpu().numpy()
    results = probability_metrics(
        probs,
        masks.numpy(),
        model_name=f"teacher0_calibrated_{dataset_name}_{calib_method}",
        threshold=FIXED_EVALUATION_THRESHOLD,
        ece_bins=ece_bins,
        include_segmentation_metrics=True,
    )
    results["probability_source"] = f"teacher0_logits_posthoc_{calib_method}"
    return results


def _selection_score(results: dict[str, Any], selection_metric: str) -> float:
    if selection_metric not in FP_SMOOTHING_SELECTION_METRICS:
        raise ValueError(
            "fp_smoothing.selection_metric supports only these metrics: "
            f"{', '.join(FP_SMOOTHING_SELECTION_METRICS)}. Received: {selection_metric}"
        )
    return float(results[selection_metric])


def _checkpoint_matches_fp_candidate(
    checkpoint: dict[str, Any],
    config: ExperimentConfig,
    dataset_name: str,
    fp_threshold: float,
    smoothing_alpha: float,
) -> bool:
    if checkpoint.get("dataset_name") != dataset_name:
        return False
    if checkpoint.get("model_stage") != "student1_fp_smoothing_candidate":
        return False
    if checkpoint.get("calibration_method") != config.calibration.method:
        return False
    if float(checkpoint.get("fp_threshold", -1.0)) != float(fp_threshold):
        return False
    if float(checkpoint.get("smoothing_alpha", -1.0)) != float(smoothing_alpha):
        return False

    checkpoint_config = checkpoint.get("config", {})
    model_config = checkpoint_config.get("model", {})
    if model_config.get("name") != config.model.name:
        return False
    if model_config.get("input_channels") != config.model.input_channels:
        return False
    if model_config.get("pretrained") != config.model.pretrained:
        return False
    if checkpoint_config.get("runtime", {}).get("seed") != config.runtime.seed:
        return False
    if checkpoint_config.get("distillation") != config.to_dict().get("distillation"):
        return False

    dataset_config = checkpoint_config.get("dataset", {})
    for key in ("max_channels", "image_size", "binarize_masks"):
        if dataset_config.get(key) != getattr(config.dataset, key):
            return False
    calibration_config = checkpoint_config.get("calibration", {})
    current_calibration_config = config.to_dict().get("calibration", {})
    for key in ("method", "max_calibration_samples", "temperature_min", "temperature_max", "temperature_steps", "ece_bins"):
        if calibration_config.get(key) != current_calibration_config.get(key):
            return False
    return True


def _load_fp_candidate_checkpoint(
    path: Path,
    model: torch.nn.Module,
    device: torch.device,
    config: ExperimentConfig,
    dataset_name: str,
    fp_threshold: float,
    smoothing_alpha: float,
) -> tuple[bool, list[dict[str, float]], dict[str, float]]:
    if not path.exists():
        return False, [], {}
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not _checkpoint_matches_fp_candidate(
        checkpoint=checkpoint,
        config=config,
        dataset_name=dataset_name,
        fp_threshold=fp_threshold,
        smoothing_alpha=smoothing_alpha,
    ):
        return False, [], {}
    model.load_state_dict(checkpoint["model_state_dict"])
    return True, checkpoint.get("history", []), checkpoint.get("smoothing_stats", {})


def _metric_row(
    dataset_name: str,
    model_stage: str,
    calibration_method: str,
    probability_source: str,
    fp_smoothing_enabled: bool,
    auto_selected: bool,
    selection_metric: str,
    validation_results: dict[str, Any] | None = None,
    test_results: dict[str, Any] | None = None,
    selection_score: float | None = None,
    fp_threshold: float | None = None,
    smoothing_alpha: float | None = None,
    smoothing_stats: dict[str, float] | None = None,
) -> dict[str, Any]:
    stats = smoothing_stats or {}
    validation = validation_results or {}
    test = test_results or {}
    return {
        "dataset": dataset_name,
        "model_stage": model_stage,
        "calibration_method": calibration_method,
        "probability_source": probability_source,
        "fp_smoothing_enabled": fp_smoothing_enabled,
        "auto_selected": auto_selected,
        "selection_metric": selection_metric,
        "fp_threshold": fp_threshold,
        "smoothing_alpha": smoothing_alpha,
        "validation_iou": validation.get("iou"),
        "validation_precision": validation.get("precision"),
        "validation_recall": validation.get("recall"),
        "validation_f1": validation.get("f1"),
        "validation_false_positive_rate": validation.get("false_positive_rate"),
        "selection_score": selection_score,
        "test_iou": test.get("iou"),
        "test_ece": test.get("ece"),
        "test_brier": test.get("brier"),
        "test_llm": test.get("llm"),
        "test_auroc": test.get("auroc"),
        "test_accuracy": test.get("accuracy"),
        "test_precision": test.get("precision"),
        "test_recall": test.get("recall"),
        "test_f1": test.get("f1"),
        "test_false_positive_rate": test.get("false_positive_rate"),
        "true_positive_pixels": test.get("true_positive_pixels"),
        "false_positive_pixels": test.get("false_positive_pixels"),
        "false_negative_pixels": test.get("false_negative_pixels"),
        "true_negative_pixels": test.get("true_negative_pixels"),
        "fp_suspicious_ratio": stats.get("fp_suspicious_ratio"),
        "original_fp_mean": stats.get("original_fp_mean"),
        "smoothed_fp_mean": stats.get("smoothed_fp_mean"),
    }


def _write_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "dataset",
        "model_stage",
        "calibration_method",
        "fp_smoothing_enabled",
        "auto_selected",
        "selection_metric",
        "fp_threshold",
        "smoothing_alpha",
        "validation_iou",
        "validation_precision",
        "validation_recall",
        "validation_f1",
        "validation_false_positive_rate",
        "selection_score",
        "test_iou",
        "test_ece",
        "test_brier",
        "test_llm",
        "test_auroc",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_false_positive_rate",
        "true_positive_pixels",
        "false_positive_pixels",
        "false_negative_pixels",
        "true_negative_pixels",
        "fp_suspicious_ratio",
        "original_fp_mean",
        "smoothed_fp_mean",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_single_dataset_fp_smoothing(
    config: ExperimentConfig,
    dataset_name: str,
    run_name: str | None = None,
) -> dict[str, Any]:
    if config.calibration.method not in ACTIVE_CALIBRATION_METHODS:
        raise ValueError(
            "The fp_smoothing experiment supports only these calibrators: "
            f"{', '.join(ACTIVE_CALIBRATION_METHODS)}. Received: {config.calibration.method}"
        )
    if not config.fp_smoothing.enabled:
        raise ValueError("fp_smoothing.enabled must be true for the fp_smoothing experiment.")
    if config.fp_smoothing.selection_metric not in FP_SMOOTHING_SELECTION_METRICS:
        raise ValueError(
            "fp_smoothing.selection_metric supports only these metrics: "
            f"{', '.join(FP_SMOOTHING_SELECTION_METRICS)}. Received: {config.fp_smoothing.selection_metric}"
        )
    if config.fp_smoothing.auto_select:
        if not config.fp_smoothing.fp_threshold_grid:
            raise ValueError("fp_smoothing.fp_threshold_grid must not be empty when auto_select is true.")
        if not config.fp_smoothing.smoothing_alpha_grid:
            raise ValueError("fp_smoothing.smoothing_alpha_grid must not be empty when auto_select is true.")

    seed_everything(config.runtime.seed, deterministic=config.runtime.deterministic)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if config.runtime.device == "auto"
        else torch.device(config.runtime.device)
    )
    paths = build_fp_smoothing_paths(config=config, dataset_name=dataset_name, run_name=run_name)
    logger = setup_logger(f"fp_smoothing_{dataset_name}_{paths.run_dir.name}", paths.log_file)
    logger.info("Starting fp_smoothing pipeline for %s", dataset_name)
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
        logger.info("Training Teacher0 model")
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
                "model_stage": "teacher0",
                "config": config.to_dict(),
            },
        )

    val_logits, val_masks_tensor = collect_logits_and_masks(teacher, val_loader, device=device)
    calibrator = _make_calibrator(config)
    calibrator.fit(val_logits, val_masks_tensor)
    calibrator_metrics = calibrator.compute_method_metrics(val_logits, val_masks_tensor)

    logger.info("Training Student1_normal with calibrated soft labels")
    normal_student = get_model(config.model.name, config.model.input_channels, pretrained=config.model.pretrained).to(device)
    normal_student, normal_student_history = train_student(
        model=normal_student,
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
    )
    save_checkpoint(
        paths.normal_student_checkpoint,
        normal_student,
        payload={
            "history": normal_student_history,
            "dataset_name": dataset_name,
            "model_stage": "student1_normal",
            "calibration_method": config.calibration.method,
            "config": config.to_dict(),
        },
    )

    if config.fp_smoothing.auto_select:
        candidate_pairs = [
            (float(fp_threshold), float(smoothing_alpha))
            for fp_threshold in config.fp_smoothing.fp_threshold_grid
            for smoothing_alpha in config.fp_smoothing.smoothing_alpha_grid
        ]
    else:
        candidate_pairs = [
            (float(config.fp_smoothing.fp_threshold), float(config.fp_smoothing.smoothing_alpha))
        ]

    logger.info("Training/evaluating %d Student1_fp_smoothing candidate(s)", len(candidate_pairs))
    candidate_rows: list[dict[str, Any]] = []
    candidate_histories: dict[str, list[dict[str, float]]] = {}
    candidate_smoothing_stats: dict[str, dict[str, float]] = {}
    candidate_checkpoints: dict[str, str] = {}
    selected_candidate: dict[str, Any] | None = None

    for fp_threshold, smoothing_alpha in candidate_pairs:
        candidate_key = f"thr{_number_label(fp_threshold)}_alpha{_number_label(smoothing_alpha)}"
        candidate_checkpoint = _candidate_checkpoint_path(
            config=config,
            dataset_name=dataset_name,
            fp_threshold=fp_threshold,
            smoothing_alpha=smoothing_alpha,
        )
        candidate = get_model(config.model.name, config.model.input_channels, pretrained=config.model.pretrained).to(device)
        candidate_reused, candidate_history, smoothing_stats = _load_fp_candidate_checkpoint(
            path=candidate_checkpoint,
            model=candidate,
            device=device,
            config=config,
            dataset_name=dataset_name,
            fp_threshold=fp_threshold,
            smoothing_alpha=smoothing_alpha,
        )
        if candidate_reused:
            logger.info("Loaded FP smoothing candidate from %s", candidate_checkpoint)
        else:
            logger.info(
                "Training FP smoothing candidate with fp_threshold=%s smoothing_alpha=%s",
                _number_label(fp_threshold),
                _number_label(smoothing_alpha),
            )
            candidate, candidate_history, smoothing_stats = train_student_with_fp_smoothing(
                model=candidate,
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
                fp_threshold=fp_threshold,
                smoothing_alpha=smoothing_alpha,
                target_value=config.fp_smoothing.target_value,
            )
            save_checkpoint(
                candidate_checkpoint,
                candidate,
                payload={
                    "history": candidate_history,
                    "smoothing_stats": smoothing_stats,
                    "dataset_name": dataset_name,
                    "model_stage": "student1_fp_smoothing_candidate",
                    "calibration_method": config.calibration.method,
                    "fp_threshold": fp_threshold,
                    "smoothing_alpha": smoothing_alpha,
                    "target_value": config.fp_smoothing.target_value,
                    "config": config.to_dict(),
                },
            )

        candidate_val_results = evaluate_model(
            candidate,
            val_loader,
            model_name=f"student1_fp_smoothing_candidate_{dataset_name}_{candidate_key}",
            device=device,
            threshold=FIXED_EVALUATION_THRESHOLD,
            ece_bins=config.calibration.ece_bins,
            include_segmentation_metrics=True,
        )
        candidate_val_results["probability_source"] = (
            "student1_fp_smoothing_candidate_logits_sigmoid_trained_on_fp_smoothed_calibrated_soft_labels"
        )
        score = _selection_score(candidate_val_results, config.fp_smoothing.selection_metric)
        candidate_histories[candidate_key] = candidate_history
        candidate_smoothing_stats[candidate_key] = smoothing_stats
        candidate_checkpoints[candidate_key] = str(candidate_checkpoint)
        candidate_record = {
            "key": candidate_key,
            "fp_threshold": fp_threshold,
            "smoothing_alpha": smoothing_alpha,
            "checkpoint": candidate_checkpoint,
            "history": candidate_history,
            "smoothing_stats": smoothing_stats,
            "validation_results": candidate_val_results,
            "selection_score": score,
            "reused": candidate_reused,
        }
        if config.fp_smoothing.auto_select:
            candidate_rows.append(
                _metric_row(
                    dataset_name,
                    "student1_fp_smoothing_candidate",
                    config.calibration.method,
                    "student1_fp_smoothing_candidate_logits_sigmoid_trained_on_fp_smoothed_calibrated_soft_labels",
                    fp_smoothing_enabled=True,
                    auto_selected=False,
                    selection_metric=config.fp_smoothing.selection_metric,
                    validation_results=candidate_val_results,
                    test_results=None,
                    selection_score=score,
                    fp_threshold=fp_threshold,
                    smoothing_alpha=smoothing_alpha,
                    smoothing_stats=smoothing_stats,
                )
            )
        if selected_candidate is None or score > selected_candidate["selection_score"]:
            selected_candidate = candidate_record
        del candidate
        torch.cuda.empty_cache()

    if selected_candidate is None:
        raise RuntimeError("No FP smoothing candidate was available for selection.")

    selected_fp_threshold = float(selected_candidate["fp_threshold"])
    selected_smoothing_alpha = float(selected_candidate["smoothing_alpha"])
    selected_smoothing_stats = selected_candidate["smoothing_stats"]
    selected_val_results = selected_candidate["validation_results"]
    selected_score = float(selected_candidate["selection_score"])
    paths.fp_smoothing_student_checkpoint = selected_candidate["checkpoint"]

    fp_student = get_model(config.model.name, config.model.input_channels, pretrained=config.model.pretrained).to(device)
    checkpoint = load_checkpoint(paths.fp_smoothing_student_checkpoint, fp_student, map_location=device)
    fp_student_history = checkpoint.get("history", selected_candidate["history"])

    teacher_raw_val_results = evaluate_model(
        teacher,
        val_loader,
        model_name=f"teacher0_raw_{dataset_name}_val",
        device=device,
        threshold=FIXED_EVALUATION_THRESHOLD,
        ece_bins=config.calibration.ece_bins,
        include_segmentation_metrics=True,
    )
    teacher_raw_val_results["probability_source"] = "teacher0_logits_sigmoid"
    teacher_raw_test_results = evaluate_model(
        teacher,
        test_loader,
        model_name=f"teacher0_raw_{dataset_name}",
        device=device,
        threshold=FIXED_EVALUATION_THRESHOLD,
        ece_bins=config.calibration.ece_bins,
        include_segmentation_metrics=True,
    )
    teacher_raw_test_results["probability_source"] = "teacher0_logits_sigmoid"
    teacher_calibrated_val_results = _evaluate_calibrated_teacher(
        teacher=teacher,
        calibrator=calibrator,
        calib_method=config.calibration.method,
        loader=val_loader,
        dataset_name=f"{dataset_name}_val",
        device=device,
        ece_bins=config.calibration.ece_bins,
    )
    teacher_calibrated_test_results = _evaluate_calibrated_teacher(
        teacher=teacher,
        calibrator=calibrator,
        calib_method=config.calibration.method,
        loader=test_loader,
        dataset_name=dataset_name,
        device=device,
        ece_bins=config.calibration.ece_bins,
    )
    normal_student_val_results = evaluate_model(
        normal_student,
        val_loader,
        model_name=f"student1_normal_{dataset_name}_val",
        device=device,
        threshold=FIXED_EVALUATION_THRESHOLD,
        ece_bins=config.calibration.ece_bins,
        include_segmentation_metrics=True,
    )
    normal_student_val_results["probability_source"] = "student1_normal_logits_sigmoid_trained_on_calibrated_soft_labels"
    normal_student_test_results = evaluate_model(
        normal_student,
        test_loader,
        model_name=f"student1_normal_{dataset_name}",
        device=device,
        threshold=FIXED_EVALUATION_THRESHOLD,
        ece_bins=config.calibration.ece_bins,
        include_segmentation_metrics=True,
    )
    normal_student_test_results["probability_source"] = "student1_normal_logits_sigmoid_trained_on_calibrated_soft_labels"
    fp_student_test_results = evaluate_model(
        fp_student,
        test_loader,
        model_name=f"student1_fp_smoothing_selected_{dataset_name}",
        device=device,
        threshold=FIXED_EVALUATION_THRESHOLD,
        ece_bins=config.calibration.ece_bins,
        include_segmentation_metrics=True,
    )
    fp_student_test_results["probability_source"] = (
        "student1_fp_smoothing_selected_logits_sigmoid_trained_on_fp_smoothed_calibrated_soft_labels"
    )

    metric_rows = [
        _metric_row(
            dataset_name,
            "teacher0_raw",
            "raw",
            "teacher0_logits_sigmoid",
            fp_smoothing_enabled=False,
            auto_selected=False,
            selection_metric=config.fp_smoothing.selection_metric,
            validation_results=teacher_raw_val_results,
            test_results=teacher_raw_test_results,
            selection_score=None,
        ),
        _metric_row(
            dataset_name,
            "teacher0_calibrated",
            config.calibration.method,
            f"teacher0_logits_posthoc_{config.calibration.method}",
            fp_smoothing_enabled=False,
            auto_selected=False,
            selection_metric=config.fp_smoothing.selection_metric,
            validation_results=teacher_calibrated_val_results,
            test_results=teacher_calibrated_test_results,
            selection_score=None,
        ),
        _metric_row(
            dataset_name,
            "student1_normal",
            config.calibration.method,
            "student1_normal_logits_sigmoid_trained_on_calibrated_soft_labels",
            fp_smoothing_enabled=False,
            auto_selected=False,
            selection_metric=config.fp_smoothing.selection_metric,
            validation_results=normal_student_val_results,
            test_results=normal_student_test_results,
            selection_score=None,
        ),
        *candidate_rows,
        _metric_row(
            dataset_name,
            "student1_fp_smoothing_selected",
            config.calibration.method,
            "student1_fp_smoothing_selected_logits_sigmoid_trained_on_fp_smoothed_calibrated_soft_labels",
            fp_smoothing_enabled=True,
            auto_selected=config.fp_smoothing.auto_select,
            selection_metric=config.fp_smoothing.selection_metric,
            validation_results=selected_val_results,
            test_results=fp_student_test_results,
            selection_score=selected_score,
            fp_threshold=selected_fp_threshold,
            smoothing_alpha=selected_smoothing_alpha,
            smoothing_stats=selected_smoothing_stats,
        ),
    ]

    save_json(paths.config_json, config.to_dict())
    save_json(paths.split_json, split.to_dict())
    save_json(
        paths.train_log_json,
        {
            "teacher_history": teacher_history,
            "student1_normal_history": normal_student_history,
            "student1_fp_smoothing_candidate_histories": candidate_histories,
            "student1_fp_smoothing_selected_history": fp_student_history,
            "student1_fp_smoothing_candidate_stats": candidate_smoothing_stats,
            "student1_fp_smoothing_selected_stats": selected_smoothing_stats,
        },
    )
    save_json(paths.calibrator_json, {"summary": calibrator.summary(), "validation_metrics": calibrator_metrics})
    save_json(
        paths.result_json,
        {
            "dataset": dataset_name,
            "experiment": "fp_smoothing",
            "calibration_method": config.calibration.method,
            "threshold": FIXED_EVALUATION_THRESHOLD,
            "fp_smoothing_auto_select": config.fp_smoothing.auto_select,
            "selection_metric": config.fp_smoothing.selection_metric,
            "selected_fp_threshold": selected_fp_threshold,
            "selected_smoothing_alpha": selected_smoothing_alpha,
            "selected_checkpoint": str(paths.fp_smoothing_student_checkpoint),
            "split_reused": split_exists_before,
            "teacher_reused": teacher_reused,
            "metrics": metric_rows,
            "candidate_checkpoints": candidate_checkpoints,
            "teacher0_raw_validation_results": _strip_prediction_arrays(teacher_raw_val_results),
            "teacher0_raw_test_results": _strip_prediction_arrays(teacher_raw_test_results),
            "teacher0_calibrated_validation_results": _strip_prediction_arrays(teacher_calibrated_val_results),
            "teacher0_calibrated_test_results": _strip_prediction_arrays(teacher_calibrated_test_results),
            "student1_normal_validation_results": _strip_prediction_arrays(normal_student_val_results),
            "student1_normal_test_results": _strip_prediction_arrays(normal_student_test_results),
            "student1_fp_smoothing_selected_validation_results": _strip_prediction_arrays(selected_val_results),
            "student1_fp_smoothing_selected_test_results": _strip_prediction_arrays(fp_student_test_results),
            "artifacts": {
                "teacher_checkpoint": str(paths.teacher_checkpoint),
                "normal_student_checkpoint": str(paths.normal_student_checkpoint),
                "selected_fp_smoothing_student_checkpoint": str(paths.fp_smoothing_student_checkpoint),
                "calibrator": str(paths.calibrator_json),
                "metrics_csv": str(paths.result_csv),
            },
        },
    )
    _write_metrics_csv(paths.result_csv, metric_rows)

    logger.info("Finished fp_smoothing pipeline for %s", dataset_name)
    del teacher
    del normal_student
    del fp_student
    torch.cuda.empty_cache()
    gc.collect()
    return {
        "metrics": metric_rows,
        "paths": {key: str(value) for key, value in asdict(paths).items()},
        "calibrator_validation_metrics": calibrator_metrics,
    }


def run_fp_smoothing_experiment(
    config: ExperimentConfig,
    run_name_prefix: str | None = None,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for dataset_name in config.dataset.dataset_names:
        dataset_run_name = None if run_name_prefix is None else f"{run_name_prefix}_{dataset_name}"
        results.append(run_single_dataset_fp_smoothing(config=config, dataset_name=dataset_name, run_name=dataset_run_name))
    return results
