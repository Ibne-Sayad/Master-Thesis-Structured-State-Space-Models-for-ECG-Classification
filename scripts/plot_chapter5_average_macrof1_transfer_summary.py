"""Plot supplied descriptive Macro-F1 averages; no experiment/results inputs.

Requires Python 3 and matplotlib. Run from any directory:
    python scripts/plot_chapter5_average_macrof1_transfer_summary.py
Outputs a vector PDF and 600 dpi PNG under thesis_results/figures.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

SETTINGS = ("Zero-shot", "Fine-tuning (10%)", "Fine-tuning (100%)")
# Each tuple follows SETTINGS order; supplied values are used directly.
VALUES = {
    "GRU": (0.334, 0.472, 0.564),
    "Mamba": (0.341, 0.458, 0.560),
    "ResNet1D": (0.337, 0.472, 0.572),
}
COLORS = ("#0072B2", "#E69F00", "#009E73")


def main():
    output = Path(__file__).resolve().parents[1] / "thesis_results" / "figures"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.labelsize": 12, "axes.titlesize": 14,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#555555", "axes.linewidth": 0.8,
        "text.color": "#222222", "axes.labelcolor": "#222222",
        "xtick.color": "#333333", "ytick.color": "#333333",
    })
    fig, ax = plt.subplots(figsize=(10, 6.2), facecolor="white")
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.23, top=0.80)
    width = 0.22
    for i, ((model, values), color) in enumerate(zip(VALUES.items(), COLORS)):
        positions = [x + (i - 1) * width for x in range(3)]
        bars = ax.bar(positions, values, width=width, label=model,
                      color=color, edgecolor="white", linewidth=0.7, zorder=3)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in values],
                     padding=5, fontsize=10)
    ax.set_xticks(range(3), SETTINGS)
    ax.tick_params(axis="x", length=0, pad=10)
    ax.set_ylabel("Macro-F1", labelpad=10)
    # Zero baseline preserves honest bar-length comparisons; 0.65 gives headroom.
    ax.set_ylim(0, 0.65)
    ax.set_xlim(-0.55, 2.55)
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    fig.suptitle("Average Macro-F1 Across Cross-Dataset Transfer Settings",
                 x=0.535, y=0.955, fontsize=14, fontweight="semibold")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.035),
              ncol=3, frameon=False, handlelength=1.5, columnspacing=2.0)
    fig.text(0.09, 0.085,
             "Note: Descriptive averages across six cross-dataset transfer directions;\n"
             "these are not repeated-seed statistical estimates.",
             ha="left", va="center", fontsize=10, color="#444444", linespacing=1.5)
    stem = output / "chapter5_average_macrof1_transfer_summary"
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    plt.close(fig)
    print("Plotted all 9 supplied values.")
    for suffix in (".pdf", ".png"):
        print(stem.with_suffix(suffix))


if __name__ == "__main__":
    main()
