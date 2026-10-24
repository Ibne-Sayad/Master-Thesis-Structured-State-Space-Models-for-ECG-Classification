"""Plot one ResNet1D three-regime figure from three saved result files only."""

import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    ROOT / "runs/phase2/cpsc2018/resnet1d/test_metrics.json",
    ROOT / "thesis_results/tables/zero_shot_results.csv",
    ROOT / "thesis_results/tables/fine_tuning_results.csv",
)
OUTPUT = ROOT / "thesis_results/figures/chapter5_resnet_three_regimes_cpsc"


def transfer_value(data: bytes, fraction: int, regime: str) -> float:
    rows = list(csv.DictReader(data.decode("utf-8-sig").splitlines()))
    selected = [r for r in rows if r["model"] == "resnet1d"
                and r["source_dataset"] == "ptbxl" and r["target_dataset"] == "cpsc2018"
                and float(r["fine_tuning_fraction"]) == fraction
                and r["evaluation_regime"] == regime and r["split"] == "test"]
    if len(selected) != 1:
        raise ValueError(f"Expected one {regime} result, found {len(selected)}")
    return float(selected[0]["macro_f1"])


def main() -> None:
    data = [p.read_bytes() for p in SOURCES]
    before = [hashlib.sha256(b).digest() for b in data]
    reference = json.loads(data[0].decode("utf-8-sig"))
    if reference["model"] != "resnet1d" or reference["dataset"] != "cpsc2018":
        raise ValueError("Wrong in-domain model/dataset")
    values = [float(reference["test_macro_f1"]),
              transfer_value(data[1], 0, "zero_shot"),
              transfer_value(data[2], 100, "fine_tuning")]
    if values[0] != 0.5516407314774775:
        raise ValueError("In-domain value differs from the specified result")
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError("Invalid Macro-F1")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.linewidth": 0.65, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.5), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.20, top=0.87, wspace=0.28)
    titles = ("(a) In-domain", "(b) Cross-dataset", "(c) Fine-tuning")
    labels = ("CPSC2018", "PTB-XL \u2192 CPSC2018", "PTB-XL \u2192 CPSC2018")
    for ax, value, title, label in zip(axes, values, titles, labels):
        ax.bar([0], [value], width=0.44, color="#009E73", linewidth=0, zorder=3)
        ax.text(0, value + 0.025, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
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
    print("Verified Macro-F1:", values)
    print("Annotations:", [f"{v:.3f}" for v in values])
    print("Source files unchanged; no experiments executed.")


if __name__ == "__main__":
    main()
