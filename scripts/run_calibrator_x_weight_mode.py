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
from src.pipeline import run_experiment

CALIBRATORS = ["raw", "temperature", "platt", "isotonic"]
WEIGHT_MODES = ["uniform", "confidence"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Combined ablation over calibrator × weight_mode "
            "([raw, temperature, platt, isotonic] × [uniform, confidence]). "
            "Teacher is trained once per dataset and reused across all runs."
        )
    )
    parser.add_argument("--config", default="configs/calibrator_x_weight_mode.yaml")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--run-name-prefix", default=None)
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
        f"{'calibrator':<13}| {'weight_mode':<13}| "
        f"{'IoU':<7}| {'ECE':<7}| {'Brier':<7}| {'F1':<7}| {'FPR':<7}"
    )
    separator = "-" * 13 + "+" + "-" * 14 + "+" + ("-" * 8 + "+") * 4 + "-" * 8

    for dataset, rows in rows_by_dataset.items():
        print(f"\nDataset: {dataset.upper()}")
        print(header)
        print(separator)
        for row in rows:
            cal = row.get("calibrator", "?")
            wm = row.get("weight_mode", "?")
            iou = _fmt(row.get("student_iou"))
            ece = _fmt(row.get("student_ece"))
            brier = _fmt(row.get("student_brier"))
            f1 = _fmt(row.get("student_f1"))
            fpr = _fmt(row.get("student_false_positive_rate"))
            print(f"{cal:<13}| {wm:<13}| {iou}| {ece}| {brier}| {f1}| {fpr}")


def main() -> None:
    args = parse_args()
    overrides: dict = {}
    if args.datasets:
        overrides.setdefault("dataset", {})["dataset_names"] = args.datasets

    config = load_experiment_config(args.config, overrides=overrides or None)
    print_experiment_config(config)

    summary_rows: list[dict] = []
    rows_by_dataset: dict[str, list[dict]] = {}

    for calibrator in CALIBRATORS:
        for weight_mode in WEIGHT_MODES:
            run_config = load_experiment_config(args.config, overrides=overrides or None)
            run_config.calibration.method = calibrator
            run_config.distillation.weight_mode = weight_mode
            run_config.runtime.reuse_teacher_checkpoint = True
            run_prefix = args.run_name_prefix or run_config.output.experiment_name
            runs = run_experiment(
                run_config,
                run_name_prefix=f"{run_prefix}_{calibrator}_{weight_mode}",
            )

            for run in runs:
                metrics = run["metrics"]
                dataset = metrics.get("dataset", "unknown")
                row = {
                    "calibrator": calibrator,
                    "weight_mode": weight_mode,
                    "dataset": dataset,
                    **metrics,
                }
                summary_rows.append(row)
                rows_by_dataset.setdefault(dataset, []).append(row)
                print(
                    f"[{calibrator}/{weight_mode}] {dataset}: "
                    f"IoU={metrics.get('student_iou', 'N/A'):.4f}  "
                    f"ECE={metrics.get('student_ece', 'N/A'):.4f}  "
                    f"Brier={metrics.get('student_brier', 'N/A'):.4f}  "
                    f"F1={metrics.get('student_f1', 'N/A'):.4f}  "
                    f"FPR={metrics.get('student_false_positive_rate', 'N/A'):.4f}"
                )

    if not summary_rows:
        raise RuntimeError("No ablation results were produced.")

    output_dir = Path(config.output.results_dir) / f"{config.output.experiment_name}_summary"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "calibrator_x_weight_mode_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary_rows)

    (output_dir / "calibrator_x_weight_mode_summary.json").write_text(
        json.dumps(summary_rows, indent=2)
    )

    _print_summary(rows_by_dataset)
    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()
