"""Plot ten saved PTB-XL to CPSC2018 fine-tuning results; no model execution."""

import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter

ROOT = Path(__file__).resolve().parents[1]
FRACTIONS = (1, 5, 10, 25, 100)
OUTPUT = ROOT / "thesis_results/figures/chapter5_data_efficiency"


def main():
    values, hashes = {}, {}
    for model in ("gru", "mamba"):
        values[model] = []
        for fraction in FRACTIONS:
            path = ROOT / f"runs/phase4/ptbxl_to_cpsc2018/{model}/frac_{fraction}/seed_42/test_metrics.json"
            data = path.read_bytes()
            hashes[path] = hashlib.sha256(data).digest()
            row = json.loads(data.decode("utf-8-sig"))
            if (row["model"], row["source_dataset"], row["target_dataset"],
                float(row["target_fraction"]), int(row["random_seed"])) != (
                    model, "ptbxl", "cpsc2018", fraction, 42):
                raise ValueError(f"Wrong experiment identity: {path}")
            if row["mode"] != "finetune":
                raise ValueError(f"Not a fine-tuning result: {path}")
            value = float(row["test_macro_f1"])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid test Macro-F1: {path}")
            values[model].append(value)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.linewidth": 0.65, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    fig.subplots_adjust(left=0.095, right=0.98, bottom=0.21, top=0.96)
    offsets = {
        "gru": ((0, -15), (0, -15), (0, 10), (0, 10), (0, 10)),
        "mamba": ((0, 10), (0, 10), (0, -16), (0, -16), (0, -16)),
    }
    annotations = []
    for model, label, color, marker in (("gru", "GRU", "#0072B2", "o"),
                                        ("mamba", "Mamba", "#D55E00", "s")):
        # Lines connect only observed points; no interpolated measurements are added.
        ax.plot(FRACTIONS, values[model], color=color, marker=marker,
                markersize=4, linewidth=1.4, label=label, zorder=3)
        for fraction, value, offset in zip(FRACTIONS, values[model], offsets[model]):
            annotations.append(ax.annotate(f"{value:.3f}", (fraction, value),
                                           xytext=offset, textcoords="offset points",
                                           ha="center", va="center", fontsize=8,
                                           color=color))
    # Actual numerical fractions on a labelled log scale keep low-data points readable.
    ax.set_xscale("log")
    ax.set_xlim(0.75, 135)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_locator(FixedLocator(FRACTIONS))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Target training data (%) [log scale]", labelpad=7)
    ax.set_ylabel("Test Macro-F1", labelpad=7)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DDE1E5", linewidth=0.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#7B8187")
    ax.tick_params(axis="both", length=0, pad=5)
    ax.legend(loc="upper left", ncol=2, frameon=False, handlelength=2, columnspacing=1.6)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [a.get_window_extent(renderer).expanded(1.06, 1.1) for a in annotations]
    if any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1:]):
        raise ValueError("Numeric annotation labels overlap")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(OUTPUT.with_suffix(suffix), dpi=400, facecolor="white")
    plt.close(fig)
    for path, digest in hashes.items():
        if hashlib.sha256(path.read_bytes()).digest() != digest:
            raise ValueError(f"Source changed: {path}")
    for i, fraction in enumerate(FRACTIONS):
        print(f"{fraction}%: GRU={values['gru'][i]!r}; Mamba={values['mamba'][i]!r}")
    print("10 values verified; label overlap check passed; sources unchanged.")


if __name__ == "__main__":
    main()
