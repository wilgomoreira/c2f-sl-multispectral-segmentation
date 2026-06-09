from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_experiment_config, print_experiment_config
from src.data import (
    GreenDataset,
    get_or_create_split,
    load_specific_datasets,
    print_datasets_info,
    subset_by_indices,
)
from src.evaluate import evaluate_model
from src.models import get_model
from src.train import train_with_focal_loss
from src.utils import ensure_dir, get_timestamp, resolve_device, save_json, seed_everything, setup_logger


FIXED_EVALUATION_THRESHOLD = 0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Focal loss baseline for comparison against calibrated soft labels."
    )
    parser.add_argument("--config", default="configs/focal_loss_baseline.yaml")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument(
        "--alpha", type=float, nargs="+", default=None,
        help="One or more alpha values overriding the config grid.",
    )
    parser.add_argument(
        "--gamma", type=float, nargs="+", default=None,
        help="One or more gamma values overriding the config grid.",
    )
    return parser.parse_args()


def _run_one(config, dataset_name: str, alpha: float, gamma: float, device: torch.device, logger) -> dict:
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

    train_dataset = GreenDataset(train_images, train_masks, augment=True, **_ds)
    val_dataset   = GreenDataset(val_images,   val_masks,   augment=False, **_ds)
    test_dataset  = GreenDataset(test_images,  test_masks,  augment=False, **_ds)
    train_loader  = DataLoader(train_dataset, shuffle=True,  **_dl)
    val_loader    = DataLoader(val_dataset,   shuffle=False, **_dl)
    test_loader   = DataLoader(test_dataset,  shuffle=False, **_dl)

    model = get_model(
        config.model.name, config.model.input_channels, pretrained=config.model.pretrained
    ).to(device)

    logger.info("Training with focal loss alpha=%.3f gamma=%.3f on %s", alpha, gamma, dataset_name)
    model, _ = train_with_focal_loss(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=config.distillation.student_epochs,
        learning_rate=config.distillation.learning_rate,
        scheduler_factor=config.distillation.scheduler_factor,
        scheduler_patience=config.distillation.scheduler_patience,
        gradient_clip_norm=config.distillation.gradient_clip_norm,
        alpha=alpha,
        gamma=gamma,
    )

    results = evaluate_model(
        model, test_loader,
        model_name=f"focal_baseline_{dataset_name}_a{alpha:.2f}_g{gamma:.2f}",
        device=device,
        threshold=FIXED_EVALUATION_THRESHOLD,
        ece_bins=config.calibration.ece_bins,
        include_segmentation_metrics=True,
    )

    metrics = {
        "dataset": dataset_name,
        "alpha": alpha,
        "gamma": gamma,
        "iou": results["iou"],
        "ece": results["ece"],
        "brier": results["brier"],
        "f1": results.get("f1"),
        "false_positive_rate": results.get("false_positive_rate"),
        "auroc": results["auroc"],
    }
    logger.info(
        "Finished — dataset=%s alpha=%.3f gamma=%.3f iou=%.4f ece=%.4f fpr=%.4f",
        dataset_name, alpha, gamma, metrics["iou"], metrics["ece"],
        metrics.get("false_positive_rate") or float("nan"),
    )
    del model
    torch.cuda.empty_cache()
    gc.collect()
    return metrics


def _print_summary_table(rows: list[dict]) -> None:
    header = (
        f"{'alpha':>6} | {'gamma':>6} | {'dataset':>12} | "
        f"{'IoU':>6} | {'ECE':>6} | {'Brier':>7} | {'F1':>6} | {'FPR':>7}"
    )
    sep = "-" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")
    for row in rows:
        print(
            f"{row['alpha']:>6.2f} | {row['gamma']:>6.2f} | {row.get('dataset', ''):>12} | "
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
    fl_section = raw_yaml.get("focal_loss", {})
    alpha_grid: list[float] = fl_section.get("alpha_grid", [0.25])
    gamma_grid: list[float] = fl_section.get("gamma_grid", [2.0])
    if args.alpha is not None:
        alpha_grid = list(args.alpha)
    if args.gamma is not None:
        gamma_grid = list(args.gamma)

    device = resolve_device(config.runtime.device)
    log_dir = ensure_dir(Path(config.output.logs_dir))
    run_ts = get_timestamp()
    main_log_file = log_dir / f"focal_loss_full_{run_ts}.log"
    main_logger = setup_logger("focal_loss_full", main_log_file)
    main_logger.info(
        "Starting full focal loss grid: alpha=%s gamma=%s datasets=%s",
        alpha_grid, gamma_grid, config.dataset.dataset_names,
    )
    print(f"Logging full run to {main_log_file}")

    summary_rows: list[dict] = []
    for alpha in alpha_grid:
        for gamma in gamma_grid:
            for dataset_name in config.dataset.dataset_names:
                log_file = log_dir / f"focal_loss_{dataset_name}_{get_timestamp()}.log"
                logger = setup_logger(
                    f"focal_loss_baseline_{dataset_name}_a{alpha:.2f}_g{gamma:.2f}",
                    log_file,
                )
                print(f"\n{'='*60}")
                print(f"Running: alpha={alpha:.2f}  gamma={gamma:.2f}  dataset={dataset_name}")
                print(f"{'='*60}")
                summary_rows.append(_run_one(config, dataset_name, alpha, gamma, device, logger))

    if not summary_rows:
        raise RuntimeError("No results were produced.")

    _print_summary_table(summary_rows)

    output_dir = Path(config.output.results_dir) / "focal_loss_baseline_summary"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = output_dir / "focal_loss_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    (output_dir / "focal_loss_summary.json").write_text(
        json.dumps(summary_rows, indent=2)
    )
    main_logger.info("Full grid complete. Summary saved to %s", summary_csv)
    print(f"Saved summary to {summary_csv}")


if __name__ == "__main__":
    main()
