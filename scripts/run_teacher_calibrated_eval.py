from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import ACTIVE_CALIBRATION_METHODS, EnsembleCalibrator
from src.config import load_experiment_config, print_experiment_config
from src.data import GreenDataset, get_or_create_split, load_specific_datasets, subset_by_indices
from src.evaluate import probability_metrics
from src.models import get_model
from src.pipeline import collect_logits_and_masks
from src.train import load_checkpoint
from src.utils import resolve_device, seed_everything

CALIBRATORS = ACTIVE_CALIBRATION_METHODS  # ["raw", "temperature", "platt", "isotonic"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the calibrated teacher directly on the test set. "
            "No student training. Reuses existing teacher checkpoints. "
            "Calibrator is fitted on the validation set, evaluated on the test set."
        )
    )
    parser.add_argument("--config", default="configs/weight_mode_ablation.yaml")
    parser.add_argument("--datasets", nargs="*", default=None)
    return parser.parse_args()


def _fmt(value: object, width: int = 7) -> str:
    if value is None:
        return "N/A".ljust(width)
    try:
        return f"{float(value):.4f}".ljust(width)
    except (TypeError, ValueError):
        return str(value).ljust(width)


def _print_summary(rows_by_dataset: dict[str, list[dict]]) -> None:
    header = (
        f"{'calibrator':<14}| {'IoU':<7}| {'ECE':<7}| {'Brier':<7}| {'F1':<7}| {'FPR':<7}"
    )
    separator = "-" * 14 + "+" + ("-" * 8 + "+") * 4 + "-" * 8

    for dataset, rows in rows_by_dataset.items():
        print(f"\nDataset: {dataset.upper()}")
        print(header)
        print(separator)
        for row in rows:
            cal = row.get("calibrator", "?")
            print(
                f"{cal:<14}| "
                f"{_fmt(row.get('iou'))}| "
                f"{_fmt(row.get('ece'))}| "
                f"{_fmt(row.get('brier'))}| "
                f"{_fmt(row.get('f1'))}| "
                f"{_fmt(row.get('false_positive_rate'))}"
            )


def evaluate_calibrated_teacher(
    config,
    dataset_name: str,
    device: torch.device,
) -> list[dict]:
    # ── Load data ────────────────────────────────────────────────────────────
    images, masks, info = load_specific_datasets(
        base_path=config.dataset.base_path,
        dataset_names=[dataset_name],
        binarize=config.dataset.binarize_masks,
        max_channels=config.dataset.max_channels,
    )

    # ── Reuse the same split as all training runs ─────────────────────────────
    split_path = Path(config.output.splits_dir) / f"{dataset_name}_seed{config.runtime.seed}.json"
    if not split_path.exists():
        raise FileNotFoundError(
            f"Split file not found: {split_path}. "
            "Run the main pipeline first to create the split."
        )
    split = get_or_create_split(
        path=split_path,
        dataset_name=dataset_name,
        num_samples=len(images),
        seed=config.runtime.seed,
    )

    val_images = subset_by_indices(images, split.val_indices)
    test_images = subset_by_indices(images, split.test_indices)
    val_masks = subset_by_indices(masks, split.val_indices)
    test_masks = subset_by_indices(masks, split.test_indices)

    loader_kwargs = dict(
        batch_size=config.distillation.batch_size,
        shuffle=False,
        num_workers=config.runtime.num_workers,
        pin_memory=config.runtime.pin_memory,
    )
    val_loader = DataLoader(
        GreenDataset(val_images, val_masks, max_channels=config.dataset.max_channels,
                     img_size=config.dataset.image_size, augment=False),
        **loader_kwargs,
    )
    test_loader = DataLoader(
        GreenDataset(test_images, test_masks, max_channels=config.dataset.max_channels,
                     img_size=config.dataset.image_size, augment=False),
        **loader_kwargs,
    )

    # ── Load existing teacher checkpoint (no retraining) ─────────────────────
    teacher_ckpt = (
        Path(config.output.checkpoints_dir)
        / f"teacher_{dataset_name}_{config.model.name}"
          f"_c{config.model.input_channels}_seed{config.runtime.seed}.pt"
    )
    if not teacher_ckpt.exists():
        raise FileNotFoundError(
            f"Teacher checkpoint not found: {teacher_ckpt}. "
            "Run the main pipeline first to train the teacher."
        )

    teacher = get_model(
        config.model.name, config.model.input_channels, pretrained=config.model.pretrained
    ).to(device)
    load_checkpoint(teacher_ckpt, teacher, map_location=device)
    teacher.eval()
    print(f"  Loaded teacher checkpoint: {teacher_ckpt}")

    # ── Collect logits ────────────────────────────────────────────────────────
    print(f"  Collecting validation logits for calibrator fitting...")
    val_logits, val_masks_tensor = collect_logits_and_masks(teacher, val_loader, device)

    print(f"  Collecting test logits for evaluation...")
    test_logits, test_masks_tensor = collect_logits_and_masks(teacher, test_loader, device)

    test_masks_np = test_masks_tensor.numpy().flatten().astype(int)

    # ── Fit calibrator on validation set ─────────────────────────────────────
    calibrator = EnsembleCalibrator(
        max_calibration_samples=config.calibration.max_calibration_samples,
        temperature_min=config.calibration.temperature_min,
        temperature_max=config.calibration.temperature_max,
        temperature_steps=config.calibration.temperature_steps,
        ece_bins=config.calibration.ece_bins,
    )
    calibrator.fit(val_logits, val_masks_tensor)
    print(f"  Calibrator fitted on validation set ({len(val_masks_tensor)} samples).")

    # ── Evaluate each calibration method on test set ──────────────────────────
    rows: list[dict] = []
    for method in CALIBRATORS:
        test_probs_tensor = calibrator.predict_single(test_logits, method=method)
        test_probs_np = test_probs_tensor.numpy().flatten()

        m = probability_metrics(
            probs=test_probs_np,
            targets=test_masks_np,
            model_name=f"teacher_{dataset_name}_{method}",
            threshold=0.5,
            ece_bins=config.calibration.ece_bins,
            include_segmentation_metrics=True,
        )
        row = {
            "dataset": dataset_name,
            "calibrator": method,
            "iou": m["iou"],
            "ece": m["ece"],
            "brier": m["brier"],
            "f1": m.get("f1"),
            "false_positive_rate": m.get("false_positive_rate"),
            "auroc": m.get("auroc"),
            "accuracy": m.get("accuracy"),
        }
        rows.append(row)
        print(
            f"  [{method}] {dataset_name}: "
            f"IoU={row['iou']:.4f}  ECE={row['ece']:.4f}  "
            f"Brier={row['brier']:.4f}  F1={row['f1']:.4f}  "
            f"FPR={row['false_positive_rate']:.4f}"
        )

    return rows


def main() -> None:
    args = parse_args()
    overrides: dict = {}
    if args.datasets:
        overrides.setdefault("dataset", {})["dataset_names"] = args.datasets

    config = load_experiment_config(args.config, overrides=overrides or None)
    print_experiment_config(config)

    seed_everything(config.runtime.seed, deterministic=config.runtime.deterministic)
    device = resolve_device(config.runtime.device)

    output_dir = Path("results/teacher_calibrated_eval")
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict] = []
    rows_by_dataset: dict[str, list[dict]] = {}

    for dataset_name in config.dataset.dataset_names:
        print(f"\n{'='*60}\nDataset: {dataset_name.upper()}\n{'='*60}")
        rows = evaluate_calibrated_teacher(config, dataset_name, device)
        for row in rows:
            summary_rows.append(row)
            rows_by_dataset.setdefault(dataset_name, []).append(row)

    if not summary_rows:
        raise RuntimeError("No results were produced.")

    summary_path = output_dir / "teacher_calibrated_eval_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary_rows)

    (output_dir / "teacher_calibrated_eval_summary.json").write_text(
        json.dumps(summary_rows, indent=2)
    )

    _print_summary(rows_by_dataset)
    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()
