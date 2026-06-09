from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import ACTIVE_CALIBRATION_METHODS
from src.config import load_experiment_config, print_experiment_config
from src.pipeline import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the calibrator ablation with a shared frozen baseline protocol "
            "(soft-only student training, uniform weighting, fixed evaluation threshold 0.5)."
        )
    )
    parser.add_argument("--config", default="configs/calibrator_ablation.yaml")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--run-name-prefix", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {}
    if args.datasets:
        overrides.setdefault("dataset", {})["dataset_names"] = args.datasets
    config = load_experiment_config(args.config, overrides=overrides or None)
    unsupported_methods = [method for method in config.calibration.methods_to_compare if method not in ACTIVE_CALIBRATION_METHODS]
    if unsupported_methods:
        raise ValueError(
            "The active ablation flow supports only these calibrators: "
            f"{', '.join(ACTIVE_CALIBRATION_METHODS)}. "
            f"Unsupported entries: {', '.join(unsupported_methods)}"
        )
    print_experiment_config(config)

    summary_rows: list[dict[str, object]] = []
    for method in config.calibration.methods_to_compare:
        method_config = load_experiment_config(args.config, overrides=overrides or None)
        method_config.calibration.method = method
        method_config.runtime.reuse_teacher_checkpoint = True
        run_prefix = args.run_name_prefix or method_config.output.experiment_name
        runs = run_experiment(method_config, run_name_prefix=f"{run_prefix}_{method}")
        for run in runs:
            summary_rows.append(run["metrics"])

    if not summary_rows:
        raise RuntimeError("No ablation results were produced.")

    output_dir = Path(config.output.results_dir) / f"{config.output.experiment_name}_summary"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "calibrator_ablation_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    (output_dir / "calibrator_ablation_summary.json").write_text(json.dumps(summary_rows, indent=2))
    print(f"Saved summary table to {summary_path}")


if __name__ == "__main__":
    main()
