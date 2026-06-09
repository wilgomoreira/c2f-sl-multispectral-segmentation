from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


PREFERRED_COLUMNS = [
    "dataset",
    "run_name",
    "alpha_fg",
    "alpha_bg",
    "calibrator_method",
    "threshold",
    "teacher_iou",
    "student_iou",
    "delta_iou",
    "student_calib_iou",
    "teacher_ece",
    "student_ece",
    "delta_ece",
    "student_calib_ece",
    "teacher_brier",
    "student_brier",
    "delta_brier",
    "student_calib_brier",
    "teacher_f1",
    "student_f1",
    "student_calib_f1",
    "teacher_false_positive_rate",
    "student_false_positive_rate",
    "student_calib_false_positive_rate",
    "teacher_auroc",
    "student_auroc",
    "student_calib_auroc",
    "split_reused",
    "teacher_reused",
    "teacher_checkpoint",
    "student_checkpoint",
    "soft_labels_path",
    "split_file",
    "source_metrics_json",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Consolidate existing adaptive smoothing run metrics into one summary."
    )
    parser.add_argument("--results-dir", default="results")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to <results-dir>/adaptive_smoothing_summary.",
    )
    parser.add_argument("--csv-name", default="adaptive_smoothing_summary.csv")
    parser.add_argument("--json-name", default="adaptive_smoothing_summary.json")
    return parser.parse_args()


def load_metrics(metrics_path: Path) -> dict[str, Any]:
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics = payload.get("metrics", payload)
    if not isinstance(metrics, dict):
        raise ValueError(f"Expected a metrics object in {metrics_path}")
    row = dict(metrics)
    row["source_metrics_json"] = str(metrics_path)
    return row


def sort_key(row: dict[str, Any]) -> tuple:
    return (
        str(row.get("dataset", "")),
        str(row.get("calibrator_method", "")),
        float(row.get("alpha_fg", -1)),
        float(row.get("alpha_bg", -1)),
        str(row.get("run_name", "")),
    )


def collect_rows(results_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metrics_path in results_dir.glob("adaptive_smoothing_*/metrics.json"):
        if metrics_path.parent.name == "adaptive_smoothing_summary":
            continue
        rows.append(load_metrics(metrics_path))
    return sorted(rows, key=sort_key)


def fieldnames_for(rows: list[dict[str, Any]]) -> list[str]:
    all_keys = {key for row in rows for key in row}
    ordered = [key for key in PREFERRED_COLUMNS if key in all_keys]
    ordered.extend(sorted(all_keys - set(ordered)))
    return ordered


def write_summary(rows: list[dict[str, Any]], output_dir: Path, csv_name: str, json_name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = fieldnames_for(rows)

    csv_path = output_dir / csv_name
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    json_path = output_dir / json_name
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print(f"Consolidated {len(rows)} adaptive smoothing runs")
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else results_dir / "adaptive_smoothing_summary"
    rows = collect_rows(results_dir)
    if not rows:
        raise RuntimeError(f"No adaptive smoothing metrics found in {results_dir}")
    write_summary(rows, output_dir, args.csv_name, args.json_name)


if __name__ == "__main__":
    main()
