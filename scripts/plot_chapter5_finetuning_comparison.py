"""Plot saved adaptation Macro-F1 with compact values tables; no model execution."""

import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

ROOT = Path(__file__).resolve().parents[1]
TABLES = ("adaptation_results", "fine_tuning_results", "zero_shot_results")
MODELS = ("gru", "mamba", "resnet1d")
LEVELS = (0, 10, 100)
DIRECTIONS = (
    ("ptbxl", "cpsc2018"), ("ptbxl", "chapman_shaoxing"),
    ("cpsc2018", "ptbxl"), ("cpsc2018", "chapman_shaoxing"),
    ("chapman_shaoxing", "ptbxl"), ("chapman_shaoxing", "cpsc2018"),
)
SHORT = {"ptbxl": "PTB", "cpsc2018": "CPSC", "chapman_shaoxing": "CS"}
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#555555")
MARKERS = ("o", "s", "^", "D", "v", "P")
HASHES = {}


def read(path):
    data = path.read_bytes()
    HASHES[path] = hashlib.sha256(data).digest()
    return data.decode("utf-8-sig")


def identity(row):
    return (row["model"], row["source_dataset"], row["target_dataset"],
            int(float(row["fine_tuning_fraction"])))


def load_verified_values():
    tables = {name: list(csv.DictReader(read(ROOT / f"thesis_results/tables/{name}.csv").splitlines()))
              for name in TABLES}
    expected = {(m, s, t, f) for m in MODELS for s, t in DIRECTIONS for f in LEVELS}
    rows = tables["adaptation_results"]
    if len(rows) != 54 or {identity(r) for r in rows} != expected:
        raise ValueError("Adaptation table does not contain exactly the 54 expected cells")
    values = {}
    for row in rows:
        key = identity(row)
        model, source, target, fraction = key
        regime = "zero_shot" if fraction == 0 else "fine_tuning"
        corresponding = tables["zero_shot_results" if fraction == 0 else "fine_tuning_results"]
        matches = [r for r in corresponding if identity(r) == key]
        if len(matches) != 1:
            raise ValueError(f"Missing/duplicate corresponding result: {key}")
        counterpart = matches[0]
        for candidate in (row, counterpart):
            if candidate["split"] != "test" or candidate["evaluation_regime"] != regime:
                raise ValueError(f"Wrong split/regime: {key}")
        if row["artifact_path"] != counterpart["artifact_path"]:
            raise ValueError(f"Different JSON provenance: {key}")
        raw = json.loads(read(ROOT / row["artifact_path"]))
        if raw["model"] != model or raw.get("split", "test") != "test":
            raise ValueError(f"Wrong JSON identity: {key}")
        if fraction == 0:
            if raw["dataset"] != target or Path(row["artifact_path"]).name != f"{model}_{source}_to_{target}.json":
                raise ValueError(f"Zero-shot JSON is not the corresponding external evaluation: {key}")
        else:
            if (raw["source_dataset"], raw["target_dataset"], float(raw["target_fraction"])) != (source, target, fraction):
                raise ValueError(f"Wrong fine-tuning JSON direction/fraction: {key}")
            if int(raw["random_seed"]) != 42 or int(row["seed"]) != 42:
                raise ValueError(f"Unexpected fine-tuning seed: {key}")
        value = float(row["macro_f1"])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid Macro-F1: {key}")
        for other in (float(counterpart["macro_f1"]), float(raw["test_macro_f1"])):
            if not math.isclose(value, other, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Saved metric mismatch: {key}")
        values[key] = value
    return values


def main():
    values = load_verified_values()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.linewidth": 0.65, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(6.8, 4.35))
    labels = [f"{SHORT[s]}\u2192{SHORT[t]}" for s, t in DIRECTIONS]
    handles = [Line2D([0], [0], color=c, marker=m, markersize=3.5, linewidth=1.15)
               for c, m in zip(COLORS, MARKERS)]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.995),
               ncol=3, frameon=False, fontsize=7.2, columnspacing=1.8,
               handlelength=2, labelspacing=0.65)
    for index, (model, name) in enumerate(zip(MODELS, ("GRU", "Mamba", "ResNet1D"))):
        left = 0.075 + index * 0.309
        ax = fig.add_axes([left, 0.435, 0.277, 0.375])
        for direction, color, marker in zip(DIRECTIONS, COLORS, MARKERS):
            ys = [values[(model, *direction, f)] for f in LEVELS]
            ax.plot(range(3), ys, color=color, marker=marker, markersize=3.5,
                    linewidth=1.15, zorder=3)
        ax.set_title(f"({chr(97 + index)}) {name}", fontsize=9, pad=8)
        ax.set(ylim=(0, 1), xlim=(-0.14, 2.14))
        ax.set_xticks(range(3), ["0%", "10%", "100%"])
        ax.set_xlabel("Target training data", fontsize=7.5, labelpad=5)
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
        ax.tick_params(axis="both", length=0, pad=4, labelsize=7.5)
        if index == 0:
            ax.set_ylabel("Macro-F1", labelpad=5)
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DDE1E5", linewidth=0.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#7B8187")
        # Dense trajectories make 54 marker labels overlap. Show all values below.
        table_ax = fig.add_axes([left, 0.075, 0.277, 0.25])
        table_ax.axis("off")
        cells = [[label] + [f"{values[(model, *direction, f)]:.3f}" for f in LEVELS]
                 for label, direction in zip(labels, DIRECTIONS)]
        table = table_ax.table(cellText=cells, colLabels=["Direction", "0%", "10%", "100%"],
                               cellLoc="center", colWidths=[0.37, 0.21, 0.21, 0.21],
                               bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(6.5)
        for (r, c), cell in table.get_celld().items():
            cell.set_linewidth(0)
            cell.PAD = 0.035
            if r == 0:
                cell.set_facecolor("#EDF0F3")
                cell.get_text().set_fontweight("semibold")
            elif c == 0:
                cell.get_text().set_color(COLORS[r - 1])
                cell.get_text().set_fontweight("semibold")
            elif r % 2 == 0:
                cell.set_facecolor("#F7F8F9")
    fig.text(0.52, 0.019,
             "PTB = PTB-XL; CPSC = CPSC2018; CS = Chapman-Shaoxing. 0% = zero-shot.",
             ha="center", fontsize=6.7, color="#50565C")
    out = ROOT / "thesis_results/figures/chapter5_finetuning_comparison"
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(out.with_suffix(suffix), dpi=400, facecolor="white")
    plt.close(fig)
    for path, digest in HASHES.items():
        if hashlib.sha256(path.read_bytes()).digest() != digest:
            raise ValueError(f"Source changed: {path}")
    print(f"Verified {len(values)} values against 54 raw JSONs and all three tables.")
    print("0% uses only zero-shot evaluations; source files unchanged; no experiments run.")
    print("Numeric labels are in compact companion tables inside the same figure.")


if __name__ == "__main__":
    main()
