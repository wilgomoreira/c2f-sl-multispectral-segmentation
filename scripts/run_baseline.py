from __future__ import annotations

import argparse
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
            "Run the frozen calibration-aware KD baseline "
            "(soft-only student training, uniform weighting, fixed evaluation threshold 0.5)."
        )
    )
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--calibrator", default=None)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--run-name-prefix", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {}
    if args.calibrator is not None:
        overrides.setdefault("calibration", {})["method"] = args.calibrator
    if args.datasets:
        overrides.setdefault("dataset", {})["dataset_names"] = args.datasets
    config = load_experiment_config(args.config, overrides=overrides or None)
    if config.calibration.method not in ACTIVE_CALIBRATION_METHODS:
        raise ValueError(
            "The stable baseline supports only these calibrators: "
            f"{', '.join(ACTIVE_CALIBRATION_METHODS)}. "
            f"Received: {config.calibration.method}"
        )
    print_experiment_config(config)
    results = run_experiment(config, run_name_prefix=args.run_name_prefix)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
