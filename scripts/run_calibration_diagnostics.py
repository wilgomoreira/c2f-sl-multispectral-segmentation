"""
Calibration diagnostics: probability histograms, reliability diagrams, and Brier score tables.

For each dataset (qbaixo, valdoeiro, esac) and each calibrator (temperature, platt, isotonic):
  - Probability histogram (log-scale y-axis)
  - Reliability diagram (15 bins)
  - Brier score + ECE table printed to terminal

Loads: student trained with isotonic soft labels, alpha=0.0
       (adaptive_{dataset}_resnet34_isotonic_afg0p00_abg0p00_c5_seed42.pt)
Calibrators are re-fitted on student val logits, evaluated on student test logits.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import EnsembleCalibrator
from src.config import load_experiment_config
from src.data import GreenDataset, load_specific_datasets, load_split_indices, subset_by_indices
from src.models import get_model
from src.pipeline import collect_logits_and_masks
from src.train import load_checkpoint
from src.utils import resolve_device, seed_everything


DATASETS = ["qbaixo", "valdoeiro", "esac"]
CALIBRATORS = ["temperature", "platt", "isotonic"]
CALIBRATOR_COLORS = {"temperature": "#2196F3", "platt": "#4CAF50", "isotonic": "#F44336"}
N_BINS = 15
SEED = 42


def brier_score(probs: np.ndarray, targets: np.ndarray) -> float:
    return float(np.mean((probs.flatten() - targets.flatten()) ** 2))


def expected_calibration_error(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    p = probs.flatten()
    t = targets.flatten()
    boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (p > boundaries[i]) & (p <= boundaries[i + 1])
        if mask.any():
            ece += abs(t[mask].mean() - p[mask].mean()) * mask.mean()
    return float(ece)


def reliability_curve(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15):
    """Returns (mean_predicted, fraction_positives, bin_counts) for non-empty bins."""
    p = probs.flatten()
    t = targets.flatten()
    boundaries = np.linspace(0, 1, n_bins + 1)
    mean_pred, frac_pos, counts = [], [], []
    for i in range(n_bins):
        mask = (p > boundaries[i]) & (p <= boundaries[i + 1])
        if mask.any():
            mean_pred.append(p[mask].mean())
            frac_pos.append(t[mask].mean())
            counts.append(mask.sum())
    return np.array(mean_pred), np.array(frac_pos), np.array(counts)


def make_diagnostic_figure(
    dataset_name: str,
    probs_by_cal: dict[str, np.ndarray],
    targets: np.ndarray,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Calibration Diagnostics — {dataset_name.upper()}", fontsize=14, fontweight="bold")

    ax_hist, ax_rel, ax_brier = axes

    # ── 1. Probability histogram ───────────────────────────────────────────────
    bins = np.linspace(0, 1, 31)
    for name, probs in probs_by_cal.items():
        ax_hist.hist(
            probs.flatten(),
            bins=bins,
            alpha=0.6,
            label=name,
            color=CALIBRATOR_COLORS[name],
            density=False,
        )
    ax_hist.set_yscale("log")
    ax_hist.set_xlabel("Predicted probability")
    ax_hist.set_ylabel("Pixel count (log scale)")
    ax_hist.set_title("Probability distribution (test set)")
    ax_hist.legend()

    # ── 2. Reliability diagram ─────────────────────────────────────────────────
    ax_rel.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    for name, probs in probs_by_cal.items():
        mean_pred, frac_pos, _ = reliability_curve(probs, targets, n_bins=N_BINS)
        ax_rel.plot(mean_pred, frac_pos, "o-", color=CALIBRATOR_COLORS[name], label=name, ms=4)
    ax_rel.set_xlim(0, 1)
    ax_rel.set_ylim(0, 1)
    ax_rel.set_xlabel("Mean predicted probability")
    ax_rel.set_ylabel("Fraction of positives")
    ax_rel.set_title(f"Reliability diagram ({N_BINS} bins)")
    ax_rel.legend()

    # ── 3. Brier score bar chart ────────────────────────────────────────────────
    names = list(probs_by_cal.keys())
    briers = [brier_score(probs_by_cal[n], targets) for n in names]
    eces = [expected_calibration_error(probs_by_cal[n], targets, n_bins=N_BINS) for n in names]
    x = np.arange(len(names))
    width = 0.35
    bars_b = ax_brier.bar(x - width / 2, briers, width, label="Brier", color=[CALIBRATOR_COLORS[n] for n in names], alpha=0.8)
    bars_e = ax_brier.bar(x + width / 2, eces, width, label="ECE", color=[CALIBRATOR_COLORS[n] for n in names], alpha=0.4, edgecolor="black")
    ax_brier.set_xticks(x)
    ax_brier.set_xticklabels(names)
    ax_brier.set_ylabel("Score")
    ax_brier.set_title("Brier score vs ECE")
    ax_brier.legend()
    for bar, val in zip(bars_b, briers):
        ax_brier.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001, f"{val:.4f}", ha="center", va="bottom", fontsize=8)
    for bar, val in zip(bars_e, eces):
        ax_brier.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001, f"{val:.4f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    return fig


def student_ckpt_path(checkpoints_dir: Path, dataset_name: str) -> Path:
    # Prefer adaptive (isotonic, afg0p00, abg0p00) as it explicitly encodes alpha=0.0
    adaptive = checkpoints_dir / f"adaptive_{dataset_name}_resnet34_isotonic_afg0p00_abg0p00_c5_seed{SEED}.pt"
    if adaptive.exists():
        return adaptive
    # Fall back to plain isotonic student
    plain = checkpoints_dir / f"student_{dataset_name}_resnet34_isotonic_c5_seed{SEED}.pt"
    if plain.exists():
        return plain
    # esac uses "_normal" naming
    normal = checkpoints_dir / f"student_{dataset_name}_resnet34_isotonic_normal_c5_seed{SEED}.pt"
    if normal.exists():
        return normal
    raise FileNotFoundError(
        f"No isotonic student checkpoint found for {dataset_name} in {checkpoints_dir}"
    )


def run_dataset(
    dataset_name: str,
    config,
    device: torch.device,
    out_dir: Path,
) -> dict[str, dict[str, float]]:
    print(f"\n{'='*60}\n  Dataset: {dataset_name.upper()}\n{'='*60}")

    # ── Load data ────────────────────────────────────────────────────────────
    images, masks, _ = load_specific_datasets(
        base_path=config.dataset.base_path,
        dataset_names=[dataset_name],
        binarize=config.dataset.binarize_masks,
        max_channels=config.dataset.max_channels,
    )
    split_path = PROJECT_ROOT / "splits" / f"{dataset_name}_seed{SEED}.json"
    split = load_split_indices(split_path)

    val_images = subset_by_indices(images, split.val_indices)
    test_images = subset_by_indices(images, split.test_indices)
    val_masks_list = subset_by_indices(masks, split.val_indices)
    test_masks_list = subset_by_indices(masks, split.test_indices)

    loader_kw = dict(
        batch_size=config.distillation.batch_size,
        shuffle=False,
        num_workers=config.runtime.num_workers,
        pin_memory=config.runtime.pin_memory,
    )
    val_loader = DataLoader(
        GreenDataset(val_images, val_masks_list, max_channels=config.dataset.max_channels,
                     img_size=config.dataset.image_size, augment=False),
        **loader_kw,
    )
    test_loader = DataLoader(
        GreenDataset(test_images, test_masks_list, max_channels=config.dataset.max_channels,
                     img_size=config.dataset.image_size, augment=False),
        **loader_kw,
    )

    # ── Load student ─────────────────────────────────────────────────────────
    ckpt_path = student_ckpt_path(PROJECT_ROOT / "checkpoints", dataset_name)
    print(f"  Loading student checkpoint: {ckpt_path.name}")
    student = get_model(config.model.name, config.model.input_channels, pretrained=False).to(device)
    load_checkpoint(ckpt_path, student, map_location=device)
    student.eval()

    # ── Collect logits ────────────────────────────────────────────────────────
    print("  Collecting val logits (for calibrator fitting)...")
    val_logits, val_masks_t = collect_logits_and_masks(student, val_loader, device)

    print("  Collecting test logits...")
    test_logits, test_masks_t = collect_logits_and_masks(student, test_loader, device)
    test_masks_np = test_masks_t.numpy().flatten().astype(np.float32)

    # ── Fit calibrators on student val set ───────────────────────────────────
    print("  Fitting calibrators on student val set...")
    calibrator = EnsembleCalibrator(
        max_calibration_samples=config.calibration.max_calibration_samples,
        temperature_min=config.calibration.temperature_min,
        temperature_max=config.calibration.temperature_max,
        temperature_steps=config.calibration.temperature_steps,
        ece_bins=config.calibration.ece_bins,
    )
    calibrator.fit(val_logits, val_masks_t)

    # ── Apply calibrators to test logits ──────────────────────────────────────
    probs_by_cal: dict[str, np.ndarray] = {}
    metrics: dict[str, dict[str, float]] = {}
    for method in CALIBRATORS:
        probs_t = calibrator.predict_single(test_logits, method=method)
        probs_np = probs_t.numpy().flatten()
        probs_by_cal[method] = probs_np
        metrics[method] = {
            "brier": brier_score(probs_np, test_masks_np),
            "ece": expected_calibration_error(probs_np, test_masks_np, n_bins=N_BINS),
        }
        print(f"  [{method}] Brier={metrics[method]['brier']:.4f}  ECE={metrics[method]['ece']:.4f}")

    # ── Generate and save figure ──────────────────────────────────────────────
    fig = make_diagnostic_figure(dataset_name, probs_by_cal, test_masks_np)
    out_path = out_dir / f"calibration_diagnostics_{dataset_name}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")

    return metrics


def print_brier_table(all_metrics: dict[str, dict[str, dict[str, float]]]) -> None:
    print("\n" + "=" * 65)
    print("  BRIER SCORE & ECE TABLE (student, isotonic α=0.0, test set)")
    print("=" * 65)
    header = f"{'dataset':<12}{'calibrator':<14}{'Brier':>8}{'ECE':>10}"
    print(header)
    print("-" * 65)
    for dataset, cal_metrics in all_metrics.items():
        for cal, m in cal_metrics.items():
            print(f"{dataset:<12}{cal:<14}{m['brier']:>8.4f}{m['ece']:>10.4f}")
        print()


def main() -> None:
    seed_everything(SEED, deterministic=True)

    config = load_experiment_config(
        PROJECT_ROOT / "configs" / "baseline.yaml",
        overrides={"dataset": {"dataset_names": DATASETS}},
    )
    device = resolve_device(config.runtime.device)
    print(f"Device: {device}")

    out_dir = PROJECT_ROOT / "results" / "calibration_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_metrics: dict[str, dict[str, dict[str, float]]] = {}
    for dataset_name in DATASETS:
        all_metrics[dataset_name] = run_dataset(dataset_name, config, device, out_dir)

    print_brier_table(all_metrics)
    print(f"\nAll plots saved to: {out_dir}")


if __name__ == "__main__":
    main()
