"""Plot Chapter 5 F2 from saved test results only; never execute a model.

Run from any directory with a Python environment providing matplotlib:
    python scripts/plot_chapter5_three_panel_comparison.py
"""

from __future__ import annotations

import csv
import argparse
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
STEM = ROOT / "thesis_results/figures/chapter5_three_panel_comparison"
NOTE = ROOT / "docs/chapter5_three_panel_comparison_note.md"
DATASETS = ("ptbxl", "cpsc2018", "chapman_shaoxing")
NAMES = dict(zip(DATASETS, ("PTB-XL", "CPSC2018", "Chapman-Shaoxing")))
MODELS = ("gru", "mamba", "resnet1d")
MODEL_NAMES = ("GRU", "Mamba", "ResNet1D")
COLORS = ("#0072B2", "#D55E00", "#009E73")
DIRECTIONS = (
    ("ptbxl", "cpsc2018"),
    ("ptbxl", "chapman_shaoxing"),
    ("cpsc2018", "ptbxl"),
    ("cpsc2018", "chapman_shaoxing"),
    ("chapman_shaoxing", "ptbxl"),
    ("chapman_shaoxing", "cpsc2018"),
)
SELECTED = "results/phase2_final/phase2_selected_models_summary.csv"
ZERO = "thesis_results/tables/zero_shot_results.csv"
TUNED = "thesis_results/tables/fine_tuning_results.csv"
INPUT_HASHES: dict[str, str] = {}


def read_bytes(relative: str) -> bytes:
    data = (ROOT / relative).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    previous = INPUT_HASHES.setdefault(relative, digest)
    if previous != digest:
        raise ValueError(f"Source changed during plotting: {relative}")
    return data


def read_json(relative: str) -> dict:
    return json.loads(read_bytes(relative).decode("utf-8-sig"))


def read_csv(relative: str) -> list[dict[str, str]]:
    return list(csv.DictReader(read_bytes(relative).decode("utf-8-sig").splitlines()))


def checked_f1(value: object) -> float:
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ValueError(f"Invalid Macro-F1: {value}")
    return number


def assert_close(table_value: object, raw: dict, relative: str) -> float:
    value = checked_f1(table_value)
    if not math.isclose(value, checked_f1(raw["test_macro_f1"]), rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"CSV / JSON Macro-F1 mismatch: {relative}")
    return value  # Plot the requested table value, retaining its saved precision.


def load_results() -> tuple[list[dict], list[dict], list[dict]]:
    selected = read_csv(SELECTED)
    in_domain = []
    for dataset in DATASETS:
        for model in MODELS:
            if model == "resnet1d":
                relative = f"runs/phase2/{dataset}/resnet1d/test_metrics.json"
                raw = read_json(relative)
                value = checked_f1(raw["test_macro_f1"])
            else:
                matches = [r for r in selected if r["dataset"] == dataset and r["model"] == model]
                if len(matches) != 1:
                    raise ValueError(f"Expected one selected result: {dataset}/{model}")
                row = matches[0]
                expected = "gru_h128_l3" if model == "gru" else (
                    "mamba_d128_l6" if dataset == "ptbxl" else "mamba_d128_l6_s16"
                )
                if row["experiment_name"] != expected:
                    raise ValueError(f"Unexpected selected architecture: {row}")
                relative = f"results/architecture_search/{dataset}/{expected}/test_metrics.json"
                raw = read_json(relative)
                value = assert_close(row["macro_f1"], raw, relative)
            if raw["model"] != model or raw["dataset"] != dataset:
                raise ValueError(f"Wrong in-domain identity: {relative}")
            in_domain.append(dict(model=model, key=dataset, value=value, artifact=relative))

    external = []
    for table, regime, fraction in ((ZERO, "zero_shot", 0), (TUNED, "fine_tuning", 100)):
        rows = [r for r in read_csv(table) if r["model"] in MODELS
                and r["split"] == "test" and r["evaluation_regime"] == regime
                and float(r["fine_tuning_fraction"]) == fraction
                and r["source_dataset"] != r["target_dataset"]]
        if len(rows) != 18:
            raise ValueError(f"Expected 18 external test results: {table}, got {len(rows)}")
        results = []
        for direction in DIRECTIONS:
            for model in MODELS:
                matches = [r for r in rows if (r["source_dataset"], r["target_dataset"]) == direction
                           and r["model"] == model]
                if len(matches) != 1:
                    raise ValueError(f"Missing/duplicate result: {table}/{direction}/{model}")
                row = matches[0]
                relative = row["artifact_path"]
                raw = read_json(relative)
                if raw["model"] != model or raw.get("split", "test") != "test":
                    raise ValueError(f"Wrong model/split: {relative}")
                if fraction == 100:
                    if (raw["source_dataset"], raw["target_dataset"]) != direction:
                        raise ValueError(f"Wrong fine-tuning direction: {relative}")
                    if float(raw["target_fraction"]) != 100 or int(raw["random_seed"]) != 42 or int(row["seed"]) != 42:
                        raise ValueError(f"Wrong fraction/seed: {relative}")
                elif raw["dataset"] != direction[1] or Path(relative).name != f"{model}_{direction[0]}_to_{direction[1]}.json":
                    raise ValueError(f"Wrong zero-shot direction: {relative}")
                value = assert_close(row["macro_f1"], raw, relative)
                results.append(dict(model=model, key=direction, value=value, artifact=relative))
        external.append(results)
    return in_domain, *external


def make_figure(panels: tuple[list[dict], ...]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.labelsize": 9, "xtick.labelsize": 8.2, "ytick.labelsize": 8.5,
        "axes.linewidth": 0.65, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(3, 1, figsize=(7.8, 9.5), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.89, bottom=0.135, hspace=0.79)
    fig.suptitle("Selected ECG classifiers across experimental regimes", y=0.982,
                 fontsize=13, fontweight="semibold")
    fig.legend([Patch(facecolor=c) for c in COLORS], MODEL_NAMES, loc="upper center",
               bbox_to_anchor=(0.5, 0.953), ncol=3, frameon=False,
               handlelength=1.6, columnspacing=2.6, fontsize=10)
    titles = (
        "(a) In-domain: independently trained reference performance",
        "(b) Zero-shot cross-dataset performance",
        "(c) Fine-tuned performance: 100% target training data",
    )
    # Break the longest name at its existing hyphen to keep adjacent labels apart.
    wrapped_names = {key: name.replace("Chapman-Shaoxing", "Chapman-\nShaoxing")
                     for key, name in NAMES.items()}
    direction_labels = [f"{wrapped_names[source]}\n\u2192 {wrapped_names[target]}"
                        for source, target in DIRECTIONS]
    for index, (ax, rows, title) in enumerate(zip(axes, panels, titles)):
        keys = DATASETS if index == 0 else DIRECTIONS
        width = 0.23
        for offset, (model, color) in enumerate(zip(MODELS, COLORS)):
            values = [next(r["value"] for r in rows if r["model"] == model and r["key"] == key)
                      for key in keys]
            positions = [i + (offset - 1) * width for i in range(len(keys))]
            ax.bar(positions, values, width=width * 0.92, color=color, linewidth=0, zorder=3)
        ax.set_title(title, loc="left", pad=10, fontsize=10.2, fontweight="semibold")
        ax.set_ylim(0, 1)
        ax.set_xlim(-0.55, len(keys) - 0.45)
        ax.set_ylabel("Macro-F1", labelpad=8)
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
        ax.grid(axis="y", color="#DDE1E5", linewidth=0.65, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#7B8187")
        ax.tick_params(axis="both", length=0)
        ax.tick_params(axis="x", pad=7)
        ax.set_xticks(range(len(keys)), [NAMES[k] for k in keys] if index == 0 else direction_labels)
        ax.set_axisbelow(True)
    fig.text(0.5, 0.027,
             "Test-set Macro-F1; decision threshold 0.5.\n"
             "In-domain references are trained independently; fine-tuning uses seed 42.",
             ha="center", va="bottom", fontsize=8, color="#50565C", linespacing=1.55)
    STEM.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(STEM.with_suffix(".pdf"), metadata={"Title": "Chapter 5: Three experimental regimes", "Creator": Path(__file__).name})
    fig.savefig(STEM.with_suffix(".png"), dpi=400)
    plt.close(fig)


def write_note(panels: tuple[list[dict], ...]) -> None:
    direct = [SELECTED, *(f"runs/phase2/{d}/resnet1d/test_metrics.json" for d in DATASETS), ZERO, TUNED]
    lines = [
        "# Chapter 5 Figure F2 — source and plotting note", "",
        "Generated from existing saved test results only. No training, inference, evaluation, or experiments were run. "
        "No result JSON/CSV or checkpoint was modified. All read source files were SHA-256 checked for changes during generation.", "",
        "## Direct figure inputs", "", *[f"- `{p}`" for p in direct], "",
        "## Panels and filtering", "",
        "- **(a)** Independently trained in-domain reference performance on PTB-XL, CPSC2018 and Chapman-Shaoxing: "
        "selected GRU (h128/l3), selected Mamba (d128/l6/s16), and original ResNet1D. "
        "This is an independently trained reference, not a stage of the same transfer run.",
        "- **(b)** All six external source→target directions, three models, test split, zero-shot regime, numeric fraction 0; no diagonal/in-domain rows.",
        "- **(c)** Same directions and model order as (b), test split, fine-tuning regime, numeric `fine_tuning_fraction == 100`, seed 42; all lower fractions excluded.", "",
        "Both external panels use: PTB-XL → CPSC2018; PTB-XL → Chapman-Shaoxing; CPSC2018 → PTB-XL; "
        "CPSC2018 → Chapman-Shaoxing; Chapman-Shaoxing → PTB-XL; Chapman-Shaoxing → CPSC2018.", "",
        "## Schema resolution and verification", "",
        "CSV metric column `macro_f1` maps to JSON `test_macro_f1`. Dataset keys `ptbxl`, `cpsc2018`, "
        "`chapman_shaoxing` map to the display names above. Fine-tuning fraction 100 means 100 percent, not 1.0. "
        "PTB-XL's selected Mamba folder is `mamba_d128_l6`; the other datasets use `mamba_d128_l6_s16`; both have state size 16. "
        "The selected-model summary supplies panel (a), rather than the consolidated original-baseline in-domain table.", "",
        "The script verifies unique complete cells (9/18/18), model/dataset/direction identities, fraction/seed, finite values in [0,1], "
        "and every plotted CSV Macro-F1 against its saved JSON within absolute tolerance 1e-12. "
        "CSV values are plotted without additional rounding; JSON supplies the original ResNet1D values. "
        "This validates saved artifacts; it does not recompute predictions or metrics.", "",
        "## Presentation and reproduction", "",
        "Three stacked panels preserve readable full dataset/direction labels on a thesis page. All share y=[0,1]; "
        "GRU blue (#0072B2), Mamba vermilion (#D55E00), ResNet1D green (#009E73). "
        "Macro-F1 only, threshold 0.5, no error bars. PDF embeds TrueType fonts; PNG is 400 dpi (3120×3800 pixels).", "",
        "Outputs: `thesis_results/figures/chapter5_three_panel_comparison.pdf` and "
        "`thesis_results/figures/chapter5_three_panel_comparison.png`. Plotting script: "
        "`scripts/plot_chapter5_three_panel_comparison.py`.", "",
        "From the repository root: `.venv\\Scripts\\python.exe scripts/plot_chapter5_three_panel_comparison.py`. "
        "Requires matplotlib; reads CSV/JSON only. Re-running overwrites this figure pair and note only.", "",
        "<details>", "<summary>Exact per-observation saved JSON verification sources</summary>", "",
        "| Panel | Model | Dataset / direction | Macro-F1 | Saved JSON |",
        "|---|---|---|---:|---|",
    ]
    for letter, rows in zip("abc", panels):
        for row in rows:
            key = row["key"]
            label = NAMES[key] if isinstance(key, str) else f"{NAMES[key[0]]} → {NAMES[key[1]]}"
            lines.append(f"| ({letter}) | {MODEL_NAMES[MODELS.index(row['model'])]} | {label} | {row['value']!r} | `{row['artifact']}` |")
    lines.extend(["", "</details>", ""])
    NOTE.parent.mkdir(parents=True, exist_ok=True)
    NOTE.write_text("\n".join(lines), encoding="utf-8")


def plot_resnet_in_domain() -> None:
    relative = "runs/phase2/cpsc2018/resnet1d/test_metrics.json"
    raw = read_json(relative)
    value = checked_f1(raw["test_macro_f1"])
    if raw["model"] != "resnet1d" or raw["dataset"] != "cpsc2018" or value != 0.5516407314774775:
        raise ValueError("ResNet1D CPSC2018 result does not match the verified value")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.linewidth": 0.65, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(2.55, 2.65))
    fig.subplots_adjust(left=0.24, right=0.97, bottom=0.23, top=0.96)
    ax.bar([0], [value], width=0.44, color=COLORS[2], linewidth=0, zorder=3)
    ax.text(0, value + 0.025, f"{value:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set(xlim=(-0.7, 0.7), ylim=(0, 1), ylabel="Macro-F1")
    ax.set_xticks([0], ["CPSC2018 (in-domain)"])
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
    ax.grid(axis="y", color="#DDE1E5", linewidth=0.65, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#7B8187")
    ax.tick_params(axis="both", length=0, pad=6, labelsize=8)
    output = STEM.with_name("chapter5_resnet_in_domain")
    for suffix in (".pdf", ".png"):
        fig.savefig(output.with_suffix(suffix), dpi=400, facecolor="white")
    plt.close(fig)
    if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != INPUT_HASHES[relative]:
        raise ValueError("Source JSON changed during plotting")
    print(f"Verified Macro-F1={value!r}; annotation={value:.3f}; source unchanged.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resnet-in-domain-only", action="store_true")
    if parser.parse_args().resnet_in_domain_only:
        plot_resnet_in_domain()
        return
    panels = load_results()
    make_figure(panels)
    for relative, before in INPUT_HASHES.items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != before:
            raise ValueError(f"Source changed during generation: {relative}")
    write_note(panels)
    print(f"Validated {sum(map(len, panels))} observations against saved JSON; {len(INPUT_HASHES)} unchanged input files.")
    for path in (STEM.with_suffix(".pdf"), STEM.with_suffix(".png"), NOTE):
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
