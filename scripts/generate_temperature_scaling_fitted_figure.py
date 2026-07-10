"""Create a temperature-scaling sigmoid figure using fitted C2F-SL values."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


PAPER_ROOT = Path(__file__).resolve().parents[1]
JOURNAL_ROOT = Path("/home/wilgo/projects/soft_labels/04. c2f-sl-journal-extension")
OUTPUT_DIR = PAPER_ROOT / "figures"
DATASETS = ["valdoeiro", "qbaixo", "esac"]
DISPLAY_NAMES = {"valdoeiro": "VALDOEIRO", "qbaixo": "QBAIXO", "esac": "ESAC"}
COLORS = {"valdoeiro": "#7B3294", "qbaixo": "#C43B3B", "esac": "#2B6CB0"}

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def load_temperature(dataset: str, filename: str) -> float:
    path = (
        JOURNAL_ROOT
        / "results"
        / f"c2f_sl_resnet34_{dataset}_afg0p00_abg0p00_temperature"
        / filename
    )
    with path.open("r", encoding="utf-8") as handle:
        return float(json.load(handle)["summary"]["temperature"])


def main() -> None:
    logits = np.linspace(-5.0, 5.0, 700)
    temperatures = {
        dataset: {
            "generator": load_temperature(dataset, "calibrator.json"),
            "output": load_temperature(dataset, "student_calibrator.json"),
        }
        for dataset in DATASETS
    }

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "legend.fontsize": 6.8,
        }
    )
    figure, axes = plt.subplots(nrows=1, ncols=2, figsize=(7.1, 2.55), sharex=True, sharey=True)
    panel_specs = [
        ("generator", "Generator calibration"),
        ("output", "Final output calibration"),
    ]

    for axis, (stage, title) in zip(axes, panel_specs):
        axis.plot(logits, sigmoid(logits), color="#222222", linewidth=1.2, linestyle=":", label="$T=1.00$")
        for dataset in DATASETS:
            temperature = temperatures[dataset][stage]
            axis.plot(
                logits,
                sigmoid(logits / temperature),
                color=COLORS[dataset],
                linewidth=1.7,
                label=f"{DISPLAY_NAMES[dataset]}: $T={temperature:.2f}$",
            )

        axis.axvline(0.0, color="#555555", linestyle="--", linewidth=0.8)
        axis.axhline(0.5, color="#555555", linestyle="--", linewidth=0.8)
        axis.set_title(title, pad=5)
        axis.set_xlim(-5.0, 5.0)
        axis.set_ylim(-0.02, 1.02)
        axis.set_xlabel("Logit $z$")
        axis.grid(axis="both", color="#d9d9d9", linewidth=0.45)
        axis.legend(loc="upper left", frameon=False)

    axes[0].set_ylabel("Calibrated probability $\\sigma(z/T)$")
    axes[1].annotate(
        "fixed threshold\nboundary",
        xy=(0.0, 0.5),
        xytext=(1.1, 0.25),
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.75},
        color="#333333",
        ha="left",
        fontsize=7,
    )
    figure.subplots_adjust(left=0.075, right=0.995, top=0.88, bottom=0.18, wspace=0.08)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_DIR / "temperature_scaling_fitted_effect.pdf", bbox_inches="tight")
    figure.savefig(OUTPUT_DIR / "temperature_scaling_fitted_effect.png", dpi=300, bbox_inches="tight")

    vertical_figure, vertical_axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(3.35, 3.85),
        sharex=True,
        sharey=True,
    )
    for axis, (stage, title) in zip(vertical_axes, panel_specs):
        axis.plot(logits, sigmoid(logits), color="#222222", linewidth=1.1, linestyle=":", label="$T=1.00$")
        for dataset in DATASETS:
            temperature = temperatures[dataset][stage]
            axis.plot(
                logits,
                sigmoid(logits / temperature),
                color=COLORS[dataset],
                linewidth=1.5,
                label=f"{DISPLAY_NAMES[dataset]}: $T={temperature:.2f}$",
            )

        axis.axvline(0.0, color="#555555", linestyle="--", linewidth=0.75)
        axis.axhline(0.5, color="#555555", linestyle="--", linewidth=0.75)
        axis.set_title(title, pad=3, fontsize=7.5)
        axis.set_xlim(-5.0, 5.0)
        axis.set_ylim(-0.02, 1.02)
        axis.grid(axis="both", color="#d9d9d9", linewidth=0.4)
        axis.legend(loc="upper left", frameon=False, fontsize=5.9, handlelength=1.5)
        axis.set_ylabel("Probability $\\sigma(z/T)$", fontsize=7)
        axis.tick_params(labelsize=6.8)

    vertical_axes[1].set_xlabel("Logit $z$", fontsize=7)
    vertical_axes[1].annotate(
        "fixed\nthreshold",
        xy=(0.0, 0.5),
        xytext=(1.05, 0.24),
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.7},
        color="#333333",
        ha="left",
        fontsize=6.0,
    )
    vertical_figure.subplots_adjust(left=0.16, right=0.985, top=0.955, bottom=0.10, hspace=0.16)
    vertical_figure.savefig(
        OUTPUT_DIR / "temperature_scaling_fitted_effect_vertical.pdf",
        bbox_inches="tight",
    )
    vertical_figure.savefig(
        OUTPUT_DIR / "temperature_scaling_fitted_effect_vertical.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(vertical_figure)

    (OUTPUT_DIR / "temperature_scaling_fitted_effect.json").write_text(
        json.dumps(temperatures, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(temperatures, indent=2))
    print(f"Wrote {OUTPUT_DIR / 'temperature_scaling_fitted_effect.pdf'}")


if __name__ == "__main__":
    main()
