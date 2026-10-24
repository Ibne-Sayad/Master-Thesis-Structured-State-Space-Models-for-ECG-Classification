"""Plot selected Mamba in three regimes from raw saved JSON; reuse approved ResNet1D layout."""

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
    ROOT / "results/architecture_search/cpsc2018/mamba_d128_l6_s16/test_metrics.json",
    ROOT / "results/phase3_cross_dataset/mamba/mamba_ptbxl_to_cpsc2018.json",
    ROOT / "runs/phase4/ptbxl_to_cpsc2018/mamba/frac_100/seed_42/test_metrics.json",
)
OUTPUT = ROOT / "thesis_results/figures/chapter5_mamba_three_regimes_cpsc"


def main() -> None:
    data = [p.read_bytes() for p in SOURCES]
    before = [hashlib.sha256(b).digest() for b in data]
    reference, zero, tuned = [json.loads(b.decode("utf-8-sig")) for b in data]
    expected_architecture = dict(d_model=128, num_layers=6, d_state=16, d_conv=4,
                                 expand=2, dt_rank=16, dropout=0.2)
    for result in (reference, zero, tuned):
        if result["model"] != "mamba" or result["architecture"] != expected_architecture:
            raise ValueError("Expected selected optimized Mamba architecture")
    if reference["dataset"] != "cpsc2018" or reference["experiment_name"] != "mamba_d128_l6_s16":
        raise ValueError("Wrong in-domain reference")
    checkpoint = "results/architecture_search/ptbxl/mamba_d128_l6/best.pt"
    if zero["dataset"] != "cpsc2018" or zero["split"] != "test" or zero["checkpoint"] != checkpoint:
        raise ValueError("Wrong zero-shot direction or checkpoint")
    if (tuned["source_dataset"], tuned["target_dataset"], tuned["target_fraction"]) != ("ptbxl", "cpsc2018", 100):
        raise ValueError("Wrong fine-tuning direction/fraction")
    if tuned["mode"] != "finetune" or not tuned["pretrained_checkpoint"].endswith(checkpoint):
        raise ValueError("Wrong fine-tuning initialization")
    if tuned["selected_train_samples"] != tuned["available_target_train_samples"]:
        raise ValueError("Fine-tuning does not use all target training records")
    values = [float(r["test_macro_f1"]) for r in (reference, zero, tuned)]
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError("Invalid Macro-F1")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.linewidth": 0.65, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.5), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.20, top=0.87, wspace=0.28)
    titles = ("(a) In-domain", "(b) Cross-dataset", "(c) Fine-tuning")
    labels = ("CPSC2018", "PTB-XL \u2192 CPSC2018", "PTB-XL \u2192 CPSC2018")
    for ax, value, title, label in zip(axes, values, titles, labels):
        ax.bar([0], [value], width=0.44, color="#D55E00", linewidth=0, zorder=3)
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
