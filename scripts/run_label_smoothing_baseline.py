from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_experiment_config, print_experiment_config
from src.data import (
    GreenDataset,
    SoftLabelDataset,
    get_or_create_split,
    load_specific_datasets,
    print_datasets_info,
    subset_by_indices,
)
from src.calibration import EnsembleCalibrator
from src.evaluate import evaluate_model, probability_metrics
from src.models import get_model
from src.train import train_with_soft_labels
from src.utils import ensure_dir, get_timestamp, resolve_device, save_json, seed_everything, setup_logger


FIXED_EVALUATION_THRESHOLD = 0.5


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Uniform label smoothing baseline for comparison against calibrated soft labels."
    )
    parser.add_argument("--config", default="configs/label_smoothing_baseline.yaml")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument(
        "--epsilon", type=float, default=None,
        help="Run a single epsilon value instead of the config grid.",
    )
    parser.add_argument(
        "--calibrate-student", action="store_true",
        help="After training the student, calibrate it on the validation set and report both "
             "uncalibrated and calibrated metrics.",
    )
    parser.add_argument(
        "--student-calibrator", default="isotonic",
        choices=["temperature", "platt", "isotonic"],
        help="Calibration method to apply to the student (default: isotonic).",
    )
    return parser.parse_args()


def _masks_to_soft_labels(masks: list[np.ndarray]) -> list[np.ndarray]:
    # SoftLabelDataset expects (1, H, W); masks are loaded as (H, W, 1)
    return [mask.astype(np.float32).transpose(2, 0, 1) for mask in masks]


def _run_one(config, dataset_name: str, epsilon: float, device: torch.device, logger, calibrate_student: bool = False, student_calibrator: str = "isotonic") -> dict:
    seed_everything(config.runtime.seed, deterministic=config.runtime.deterministic)

    images, masks, info = load_specific_datasets(
        base_path=config.dataset.base_path,
        dataset_names=[dataset_name],
        binarize=config.dataset.binarize_masks,
        max_channels=config.dataset.max_channels,
    )
    print_datasets_info(info, len(images), len(masks))

    split_dir = ensure_dir(Path(config.output.splits_dir))
    split_json = split_dir / f"{dataset_name}_seed{config.runtime.seed}.json"
    split = get_or_create_split(
        path=split_json,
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

    # Uniform label smoothing: pass masks as soft_labels and use alpha = 2*epsilon
    # so that: y=1 → (1-2ε)*1 + 2ε*0.5 = 1-ε  and  y=0 → 2ε*0.5 = ε
    soft_labels = _masks_to_soft_labels(train_masks)
    train_dataset = SoftLabelDataset(
        images=train_images,
        masks=train_masks,
        soft_labels=soft_labels,
        alpha_fg=2.0 * epsilon,
        alpha_bg=2.0 * epsilon,
        augment=True,
        **_ds,
    )
    train_loader = DataLoader(train_dataset, shuffle=True, **_dl)

    model = get_model(
        config.model.name, config.model.input_channels, pretrained=config.model.pretrained
    ).to(device)

    logger.info("Training with epsilon=%.3f on %s", epsilon, dataset_name)
    model, _ = train_with_soft_labels(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=config.distillation.student_epochs,
        learning_rate=config.distillation.learning_rate,
        scheduler_factor=config.distillation.scheduler_factor,
        scheduler_patience=config.distillation.scheduler_patience,
        gradient_clip_norm=config.distillation.gradient_clip_norm,
    )

    results = evaluate_model(
        model, test_loader,
        model_name=f"ls_baseline_{dataset_name}_eps{epsilon:.2f}",
        device=device,
        threshold=FIXED_EVALUATION_THRESHOLD,
        ece_bins=config.calibration.ece_bins,
        include_segmentation_metrics=True,
    )

    calib_results: dict = {}
    if calibrate_student:
        logger.info("Calibrating student on validation set using %s", student_calibrator)
        val_logits, val_masks_tensor = _collect_logits_and_masks(model, val_loader, device)
        calibrator_obj = EnsembleCalibrator(
            max_calibration_samples=config.calibration.max_calibration_samples,
            temperature_min=config.calibration.temperature_min,
            temperature_max=config.calibration.temperature_max,
            temperature_steps=config.calibration.temperature_steps,
            ece_bins=config.calibration.ece_bins,
        )
        calibrator_obj.fit(val_logits, val_masks_tensor)
        test_logits, test_masks_tensor = _collect_logits_and_masks(model, test_loader, device)
        calib_probs_np = (
            calibrator_obj.predict_single(test_logits, method=student_calibrator)
            .detach().cpu().numpy()
        )
        calib_results = probability_metrics(
            calib_probs_np,
            test_masks_tensor.numpy(),
            model_name=f"ls_baseline_calib_{dataset_name}_eps{epsilon:.2f}",
            threshold=FIXED_EVALUATION_THRESHOLD,
            ece_bins=config.calibration.ece_bins,
            include_segmentation_metrics=True,
        )
        logger.info(
            "Student calibrated — iou=%.4f  ece=%.4f",
            calib_results["iou"],
            calib_results["ece"],
        )

    metrics = {
        "dataset": dataset_name,
        "epsilon": epsilon,
        "iou": results["iou"],
        "ece": results["ece"],
        "brier": results["brier"],
        "f1": results.get("f1"),
        "false_positive_rate": results.get("false_positive_rate"),
        "auroc": results["auroc"],
    }
    if calib_results:
        metrics.update({
            "calib_iou": calib_results["iou"],
            "calib_ece": calib_results["ece"],
            "calib_brier": calib_results["brier"],
            "calib_f1": calib_results.get("f1"),
            "calib_false_positive_rate": calib_results.get("false_positive_rate"),
            "calib_auroc": calib_results["auroc"],
        })
    logger.info(
        "Finished — dataset=%s epsilon=%.3f iou=%.4f ece=%.4f",
        dataset_name, epsilon, metrics["iou"], metrics["ece"],
    )
    del model
    torch.cuda.empty_cache()
    gc.collect()
    return metrics


def _print_summary_table(rows: list[dict]) -> None:
    has_calib = any("calib_iou" in row for row in rows)
    if has_calib:
        header = (
            f"{'epsilon':>8} | {'dataset':>12} | "
            f"{'IoU':>6} | {'ECE':>6} | {'IoU_cal':>7} | {'ECE_cal':>7}"
        )
    else:
        header = (
            f"{'epsilon':>8} | {'dataset':>12} | "
            f"{'IoU':>6} | {'ECE':>6} | {'Brier':>7} | {'F1':>6} | {'FPR':>7}"
        )
    sep = "-" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")
    for row in rows:
        if has_calib:
            print(
                f"{row['epsilon']:>8.2f} | {row.get('dataset', ''):>12} | "
                f"{row.get('iou', float('nan')):>6.4f} | "
                f"{row.get('ece', float('nan')):>6.4f} | "
                f"{row.get('calib_iou', float('nan')):>7.4f} | "
                f"{row.get('calib_ece', float('nan')):>7.4f}"
            )
        else:
            print(
                f"{row['epsilon']:>8.2f} | {row.get('dataset', ''):>12} | "
                f"{row.get('iou', float('nan')):>6.4f} | "
                f"{row.get('ece', float('nan')):>6.4f} | "
                f"{row.get('brier', float('nan')):>7.4f} | "
                f"{row.get('f1', float('nan')):>6.4f} | "
                f"{row.get('false_positive_rate', float('nan')):>7.4f}"
            )
    print(f"{sep}\n")


def main() -> None:
    args = parse_args()
    overrides: dict = {}
    if args.datasets:
        overrides.setdefault("dataset", {})["dataset_names"] = args.datasets
    config = load_experiment_config(args.config, overrides=overrides or None)
    print_experiment_config(config)

    raw_yaml = yaml.safe_load(Path(args.config).read_text()) or {}
    epsilon_grid: list[float] = raw_yaml.get("label_smoothing", {}).get("epsilon_grid", [0.05, 0.10, 0.15])
    if args.epsilon is not None:
        epsilon_grid = [args.epsilon]

    device = resolve_device(config.runtime.device)
    log_dir = ensure_dir(Path(config.output.logs_dir))
    logger = setup_logger(
        "label_smoothing_baseline",
        log_dir / f"label_smoothing_baseline_{get_timestamp()}.log",
    )

    summary_rows: list[dict] = []
    for epsilon in epsilon_grid:
        for dataset_name in config.dataset.dataset_names:
            print(f"\n{'='*60}")
            print(f"Running: epsilon={epsilon:.2f}  dataset={dataset_name}")
            print(f"{'='*60}")
            summary_rows.append(_run_one(config, dataset_name, epsilon, device, logger, calibrate_student=args.calibrate_student, student_calibrator=args.student_calibrator))

    if not summary_rows:
        raise RuntimeError("No results were produced.")

    _print_summary_table(summary_rows)

    output_dir = Path(config.output.results_dir) / f"{config.output.experiment_name}_summary"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = output_dir / "label_smoothing_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    (output_dir / "label_smoothing_summary.json").write_text(
        json.dumps(summary_rows, indent=2)
    )
    print(f"Saved summary to {summary_csv}")


if __name__ == "__main__":
    main()
