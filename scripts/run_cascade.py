from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import ACTIVE_CALIBRATION_METHODS
from src.cascade import ACTIVE_CASCADE_METHODS, run_cascade_experiment
from src.config import load_experiment_config, print_experiment_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Teacher0 -> Student1 -> Student2 cascade using the frozen active protocol "
            "(simple, anchored, or monitored Student2; soft-only training, uniform weighting, fixed threshold 0.5)."
        )
    )
    parser.add_argument("--config", default="configs/cascade.yaml")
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
            "The cascade experiment supports only these calibrators: "
            f"{', '.join(ACTIVE_CALIBRATION_METHODS)}. "
            f"Received: {config.calibration.method}"
        )
    if config.cascade.method not in ACTIVE_CASCADE_METHODS:
        raise ValueError(
            "The cascade experiment supports only these methods: "
            f"{', '.join(ACTIVE_CASCADE_METHODS)}. "
            f"Received: {config.cascade.method}"
        )
    print_experiment_config(config)
    cascade_runs = run_cascade_experiment(config, run_name_prefix=args.run_name_prefix)
    print(json.dumps(cascade_runs, indent=2))


if __name__ == "__main__":
    main()
