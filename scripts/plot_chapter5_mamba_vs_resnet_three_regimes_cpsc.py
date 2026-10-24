"""Create one two-model preview using saved JSON/CSV results only."""

import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("mamba", "resnet1d")
COLORS = ("#D55E00", "#009E73")
SOURCES = (
    ROOT / "results/architecture_search/cpsc2018/mamba_d128_l6_s16/test_metrics.json",
    ROOT / "runs/phase2/cpsc2018/resnet1d/test_metrics.json",
    ROOT / "thesis_results/tables/zero_shot_results.csv",
    ROOT / "thesis_results/tables/fine_tuning_results.csv",
)
OUTPUT = ROOT / "thesis_results/figures/chapter5_mamba_vs_resnet_three_regimes_cpsc"


def transfer_values(data: bytes, fraction: int, regime: str) -> list[float]:
    rows = list(csv.DictReader(data.decode("utf-8-sig").splitlines()))
    values = []
    for model in MODELS:
        selected = [r for r in rows if r["model"] == model and r["source_dataset"] == "ptbxl"
                    and r["target_dataset"] == "cpsc2018" and r["split"] == "test"
                    and float(r["fine_tuning_fraction"]) == fraction
                    and r["evaluation_regime"] == regime]
        if len(selected) != 1:
            raise ValueError(f"Expected one {model}/{regime} result, found {len(selected)}")
        values.append(float(selected[0]["macro_f1"]))
    return values


def main() -> None:
    data = [p.read_bytes() for p in SOURCES]
    before = [hashlib.sha256(b).digest() for b in data]
    references = [json.loads(b.decode("utf-8-sig")) for b in data[:2]]
    for model, row in zip(MODELS, references):
        if row["model"] != model or row["dataset"] != "cpsc2018":
            raise ValueError("Wrong in-domain model/dataset")
    if references[0]["experiment_name"] != "mamba_d128_l6_s16":
        raise ValueError("Expected selected optimized Mamba")
    values = [[float(r["test_macro_f1"]) for r in references],
              transfer_values(data[2], 0, "zero_shot"),
              transfer_values(data[3], 100, "fine_tuning")]
    if not all(math.isfinite(v) and 0 <= v <= 1 for panel in values for v in panel):
        raise ValueError("Invalid Macro-F1")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.linewidth": 0.65, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.7), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.19, top=0.78, wspace=0.28)
    fig.legend([Patch(facecolor=c) for c in COLORS], ["Mamba", "ResNet1D"],
               loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2,
               frameon=False, handlelength=1.5, columnspacing=2.5)
    titles = ("(a) In-domain", "(b) Cross-dataset", "(c) Fine-tuning")
    labels = ("CPSC2018", "PTB-XL \u2192 CPSC2018", "PTB-XL \u2192 CPSC2018")
    for ax, panel, title, label in zip(axes, values, titles, labels):
        for x, value, color in zip((-0.21, 0.21), panel, COLORS):
            ax.bar([x], [value], width=0.34, color=color, linewidth=0, zorder=3)
            ax.text(x, value + 0.025, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set(xlim=(-0.7, 0.7), ylim=(0, 1))
        ax.set_title(title, fontsize=9, pad=9)
        ax.set_xticks([0], [label])
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
        ax.grid(axis="y", color="#DDE1E5", linewidth=0.65, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#7B8187")
        ax.tick_params(axis="both", length=0, pad=6)
    axes[0].set_ylabel("Macro-F1", labelpad=6)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(OUTPUT.with_suffix(suffix), dpi=400, facecolor="white")
    plt.close(fig)
    if before != [hashlib.sha256(p.read_bytes()).digest() for p in SOURCES]:
        raise ValueError("A source changed during plotting")
    print("Verified values, Mamba then ResNet1D:", values)
    print("Source files unchanged; no experiments executed.")


if __name__ == "__main__":
    main()
