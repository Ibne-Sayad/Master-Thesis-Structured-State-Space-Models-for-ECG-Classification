"""Plot the twelve verified saved hybrid test Macro-F1 results only."""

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
DATASETS = ("ptbxl", "cpsc2018", "chapman_shaoxing")
MODELS = ("gru_mamba", "mamba_gru", "resnet1d_mamba", "mamba_resnet1d")
NAMES = ("GRU \u2192 Mamba", "Mamba \u2192 GRU", "ResNet1D \u2192 Mamba", "Mamba \u2192 ResNet1D")
COLORS = ("#56B4E9", "#E69F00", "#CC79A7", "#6A3D9A")
OUTPUT = ROOT / "thesis_results/figures/chapter5_hybrid_comparison"


def main():
    hashes = {}

    def read(path):
        data = path.read_bytes()
        hashes[path] = hashlib.sha256(data).digest()
        return data.decode("utf-8-sig")

    rows = list(csv.DictReader(read(ROOT / "thesis_results/tables/hybrid_results.csv").splitlines()))
    if len(rows) != 12 or {(r["dataset"], r["model"]) for r in rows} != {
            (d, m) for d in DATASETS for m in MODELS}:
        raise ValueError("Expected exactly twelve unique hybrid test results")
    values = {}
    for row in rows:
        dataset, model = row["dataset"], row["model"]
        relative = f"runs/Phase 4.1/hybrids/{dataset}/{model}/test_metrics.json"
        if row["artifact_path"] != relative or row["experiment_group"] != "hybrid_in_domain" or row["split"] != "test":
            raise ValueError(f"Not the expected hybrid test artifact: {row}")
        raw = json.loads(read(ROOT / relative))
        if raw["model"] != model or raw["dataset"] != dataset:
            raise ValueError(f"Wrong raw JSON identity: {relative}")
        value = float(raw["test_macro_f1"])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid test Macro-F1: {relative}")
        if not math.isclose(value, float(row["macro_f1"]), rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"CSV/JSON mismatch: {relative}")
        values[dataset, model] = value

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.linewidth": 0.65, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.9), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.16, top=0.77, wspace=0.23)
    fig.legend([Patch(facecolor=c) for c in COLORS],
               [f"H{i + 1}: {name}" for i, name in enumerate(NAMES)],
               loc="upper center", bbox_to_anchor=(0.52, 0.995), ncol=2,
               frameon=False, fontsize=7.5, handlelength=1.5, columnspacing=2.2,
               labelspacing=0.65)
    annotations = []
    for ax, dataset, title in zip(axes, DATASETS,
                                  ("(a) PTB-XL", "(b) CPSC2018", "(c) Chapman-Shaoxing")):
        ys = [values[dataset, model] for model in MODELS]
        ax.bar(range(4), ys, color=COLORS, width=0.68, linewidth=0, zorder=3)
        for i, value in enumerate(ys):
            annotations.append(ax.text(i, value + 0.022, f"{value:.3f}",
                                       ha="center", va="bottom", fontsize=7.8))
        ax.set_title(title, fontsize=9, pad=9)
        ax.set(ylim=(0, 1), xlim=(-0.65, 3.65))
        ax.set_xticks(range(4), ("H1", "H2", "H3", "H4"))
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DDE1E5", linewidth=0.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#7B8187")
        ax.tick_params(axis="both", length=0, pad=6)
    axes[0].set_ylabel("Test Macro-F1", labelpad=6)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [a.get_window_extent(renderer).expanded(1.02, 1.05) for a in annotations]
    if any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1:]):
        raise ValueError("Numeric labels overlap")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(OUTPUT.with_suffix(suffix), dpi=400, facecolor="white")
    plt.close(fig)
    for path, digest in hashes.items():
        if hashlib.sha256(path.read_bytes()).digest() != digest:
            raise ValueError(f"Source changed: {path}")
    print("Verified all 12 Macro-F1 values against raw JSON; label overlap check passed.")
    print("All thirteen source files unchanged; no experiments run.")


if __name__ == "__main__":
    main()
