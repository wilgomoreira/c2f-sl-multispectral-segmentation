from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_experiment_config, print_experiment_config
from src.pipeline_adaptive import run_adaptive_smoothing_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ablation over alpha_fg x alpha_bg for imbalance-aware soft label smoothing."
    )
    parser.add_argument("--config", default="configs/adaptive_smoothing.yaml")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument(
        "--alpha-fg", type=float, default=None,
        help="Run a single alpha_fg value instead of the config grid.",
    )
    parser.add_argument(
        "--alpha-bg", type=float, default=None,
        help="Run a single alpha_bg value instead of the config grid.",
    )
    parser.add_argument("--run-name-prefix", default=None)
    parser.add_argument(
        "--no-calibration", action="store_true",
        help="Use raw teacher probabilities (sigmoid only) as soft labels, skipping calibration.",
    )
    parser.add_argument(
        "--calibrator", default=None,
        choices=["temperature", "platt", "isotonic"],
        help="Override the calibrator method from config (temperature, platt, or isotonic).",
    )
    parser.add_argument(
        "--calibrate-student", action="store_true",
        help="After training the student, calibrate it on the validation set and report both "
             "uncalibrated and calibrated metrics.",
    )
    parser.add_argument(
        "--student-calibrator", default=None,
        choices=["temperature", "platt", "isotonic"],
        help="Calibration method for the student (default: same as --calibrator / teacher calibrator).",
    )
    return parser.parse_args()


def _print_summary_table(rows: list[dict]) -> None:
    has_calib = any("student_calib_iou" in row for row in rows)
    if has_calib:
        header = (
            f"{'alpha_fg':>8} | {'alpha_bg':>8} | {'dataset':>12} | "
            f"{'IoU':>6} | {'ECE':>6} | {'IoU_cal':>7} | {'ECE_cal':>7}"
        )
    else:
        header = (
            f"{'alpha_fg':>8} | {'alpha_bg':>8} | {'dataset':>12} | "
            f"{'IoU':>6} | {'ECE':>6} | {'Brier':>7} | {'F1':>6} | {'FPR':>7}"
        )
    sep = "-" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")
    for row in rows:
        if has_calib:
            print(
                f"{row['alpha_fg']:>8.2f} | {row['alpha_bg']:>8.2f} | "
                f"{row.get('dataset', ''):>12} | "
                f"{row.get('student_iou', float('nan')):>6.4f} | "
                f"{row.get('student_ece', float('nan')):>6.4f} | "
                f"{row.get('student_calib_iou', float('nan')):>7.4f} | "
                f"{row.get('student_calib_ece', float('nan')):>7.4f}"
            )
        else:
            print(
                f"{row['alpha_fg']:>8.2f} | {row['alpha_bg']:>8.2f} | "
                f"{row.get('dataset', ''):>12} | "
                f"{row.get('student_iou', float('nan')):>6.4f} | "
                f"{row.get('student_ece', float('nan')):>6.4f} | "
                f"{row.get('student_brier', float('nan')):>7.4f} | "
                f"{row.get('student_f1', float('nan')):>6.4f} | "
                f"{row.get('student_false_positive_rate', float('nan')):>7.4f}"
            )
    print(f"{sep}\n")


def main() -> None:
    args = parse_args()
    overrides: dict = {}
    if args.datasets:
        overrides.setdefault("dataset", {})["dataset_names"] = args.datasets
    config = load_experiment_config(args.config, overrides=overrides or None)
    print_experiment_config(config)

    single_run = args.alpha_fg is not None or args.alpha_bg is not None
    if single_run:
        if args.alpha_fg is None or args.alpha_bg is None:
            raise ValueError("Provide both --alpha-fg and --alpha-bg together, or neither.")
        alpha_fg_grid = [args.alpha_fg]
        alpha_bg_grid = [args.alpha_bg]
    else:
        alpha_fg_grid = config.adaptive_smoothing.alpha_fg_grid
        alpha_bg_grid = config.adaptive_smoothing.alpha_bg_grid

    run_prefix = args.run_name_prefix or config.output.experiment_name
    summary_rows: list[dict] = []

    for alpha_fg in alpha_fg_grid:
        for alpha_bg in alpha_bg_grid:
            print(f"\n{'='*60}")
            print(f"Running: alpha_fg={alpha_fg:.2f}  alpha_bg={alpha_bg:.2f}")
            print(f"{'='*60}")
            runs = run_adaptive_smoothing_experiment(
                config=config,
                alpha_fg=alpha_fg,
                alpha_bg=alpha_bg,
                run_name_prefix=run_prefix,
                no_calibration=args.no_calibration,
                calibrator_override=args.calibrator,
                calibrate_student=args.calibrate_student,
                student_calibrator_method=args.student_calibrator,
            )
            for run in runs:
                summary_rows.append(run["metrics"])

    if not summary_rows:
        raise RuntimeError("No results were produced.")

    _print_summary_table(summary_rows)

    output_dir = Path(config.output.results_dir) / f"{config.output.experiment_name}_summary"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = output_dir / "adaptive_smoothing_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    (output_dir / "adaptive_smoothing_summary.json").write_text(
        json.dumps(summary_rows, indent=2)
    )
    print(f"Saved summary to {summary_csv}")


if __name__ == "__main__":
    main()
