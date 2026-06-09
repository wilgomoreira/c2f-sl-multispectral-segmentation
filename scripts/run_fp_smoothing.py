from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import ACTIVE_CALIBRATION_METHODS
from src.config import load_experiment_config, print_experiment_config
from src.fp_smoothing import run_fp_smoothing_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the FP-aware soft label smoothing experiment on Student1 "
            "(calibrated Teacher0 targets, soft-only students, fixed threshold 0.5)."
        )
    )
    parser.add_argument("--config", default="configs/fp_smoothing.yaml")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--calibrator", default=None)
    parser.add_argument("--run-name-prefix", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {}
    if args.datasets:
        overrides.setdefault("dataset", {})["dataset_names"] = args.datasets
    if args.calibrator is not None:
        overrides.setdefault("calibration", {})["method"] = args.calibrator

    config = load_experiment_config(args.config, overrides=overrides)
    if config.output.experiment_name != "fp_smoothing":
        raise ValueError(f"Expected fp_smoothing experiment, received: {config.output.experiment_name}")
    if config.calibration.method not in ACTIVE_CALIBRATION_METHODS:
        raise ValueError(
            "The fp_smoothing experiment supports only these calibrators: "
            f"{', '.join(ACTIVE_CALIBRATION_METHODS)}. Received: {config.calibration.method}"
        )

    print_experiment_config(config)
    runs = run_fp_smoothing_experiment(config, run_name_prefix=args.run_name_prefix)
    print(json.dumps(runs, indent=2))


if __name__ == "__main__":
    main()
