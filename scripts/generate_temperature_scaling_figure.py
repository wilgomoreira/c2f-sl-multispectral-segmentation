"""Create a conceptual figure explaining global temperature scaling."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "figures"

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def main() -> None:
    logits = np.linspace(-5.0, 5.0, 600)
    temperatures = (
        (0.5, "T = 0.5", "#c43c35"),
        (1.0, "T = 1.0", "#2f6f9f"),
        (2.0, "T = 2.0", "#33856c"),
    )

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "legend.fontsize": 8,
        }
    )
    figure, axis = plt.subplots(figsize=(5.6, 3.15))

    for temperature, label, color in temperatures:
        axis.plot(
            logits,
            sigmoid(logits / temperature),
            label=label,
            color=color,
            linewidth=2.0,
        )

    axis.axvline(0.0, color="#4a4a4a", linestyle="--", linewidth=1.0)
    axis.axhline(0.5, color="#4a4a4a", linestyle="--", linewidth=1.0)
    axis.annotate(
        "unchanged decision\nboundary\n($z = 0$, $p = 0.5$)",
        xy=(0.0, 0.5),
        xytext=(1.25, 0.25),
        arrowprops={"arrowstyle": "->", "color": "#4a4a4a", "lw": 0.9},
        color="#333333",
        ha="left",
        fontsize=8,
    )
    axis.set_xlim(-5.0, 5.0)
    axis.set_ylim(-0.02, 1.02)
    axis.set_xlabel("Logit $z$")
    axis.set_ylabel("Calibrated probability $\\sigma(z/T)$")
    axis.set_xticks(np.arange(-5, 6, 1))
    axis.set_yticks(np.arange(0.0, 1.01, 0.2))
    axis.grid(axis="both", color="#d9d9d9", linewidth=0.6)
    axis.legend(loc="upper left", frameon=False)
    figure.tight_layout(pad=0.35)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_DIR / "temperature_scaling_effect.pdf", bbox_inches="tight")
    figure.savefig(OUTPUT_DIR / "temperature_scaling_effect.png", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
