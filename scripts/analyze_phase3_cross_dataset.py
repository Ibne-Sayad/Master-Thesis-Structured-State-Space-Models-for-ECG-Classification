"""Analyze Phase 3 cross-dataset Mamba and GRU evaluation outputs."""

from __future__ import annotations

from pathlib import Path

from matplotlib.colors import TwoSlopeNorm
import matplotlib.pyplot as plt
import pandas as pd


RESULTS_DIR = Path("results/phase3_cross_dataset")
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_FIXED_DIR = RESULTS_DIR / "figures_fixed_scale"

INPUT_FILES = {
    "mamba": RESULTS_DIR / "mamba_summary.csv",
    "gru": RESULTS_DIR / "gru_summary.csv",
}

DATASET_ORDER = ["ptbxl", "cpsc2018", "chapman_shaoxing"]
METRICS = ["macro_f1", "micro_f1", "macro_auroc", "macro_auprc", "loss"]
HEATMAP_METRICS = ["macro_f1", "macro_auroc", "macro_auprc"]
FIXED_HEATMAP_SCALES = {
    "macro_f1": (0.20, 0.60),
    "macro_auroc": (0.70, 0.93),
    "macro_auprc": (0.20, 0.70),
}
DELTA_HEATMAP_SCALES = {
    "macro_f1": (-0.06, 0.06),
    "macro_auroc": (-0.05, 0.05),
    "macro_auprc": (-0.08, 0.08),
}
DISPLAY_NAMES = {
    "ptbxl": "PTB-XL",
    "cpsc2018": "CPSC2018",
    "chapman_shaoxing": "Chapman-Shaoxing",
}


def ensure_output_dirs() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_FIXED_DIR.mkdir(parents=True, exist_ok=True)


def load_summaries() -> pd.DataFrame:
    frames = []
    for model_name, path in INPUT_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing summary file: {path}")
        dataframe = pd.read_csv(path)
        dataframe["model"] = model_name
        frames.append(dataframe)
    combined = pd.concat(frames, ignore_index=True)
    for column in ["source_dataset", "target_dataset"]:
        combined[column] = pd.Categorical(combined[column], categories=DATASET_ORDER, ordered=True)
    combined["model"] = pd.Categorical(combined["model"], categories=["mamba", "gru"], ordered=True)
    return combined.sort_values(["model", "source_dataset", "target_dataset"]).reset_index(drop=True)


def pivot_metric(dataframe: pd.DataFrame, model_name: str, metric: str) -> pd.DataFrame:
    subset = dataframe[dataframe["model"] == model_name]
    pivot = subset.pivot(index="source_dataset", columns="target_dataset", values=metric)
    return pivot.reindex(index=DATASET_ORDER, columns=DATASET_ORDER)


def save_pivot_tables(dataframe: pd.DataFrame) -> list[Path]:
    paths = []
    for model_name in ["mamba", "gru"]:
        for metric in METRICS:
            pivot = pivot_metric(dataframe, model_name, metric)
            path = TABLES_DIR / f"phase3_{model_name}_{metric}_pivot.csv"
            pivot.to_csv(path)
            paths.append(path)
    return paths


def plot_heatmap(
    pivot: pd.DataFrame,
    model_name: str,
    metric: str,
    path: Path,
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    values = pivot.to_numpy(dtype=float)
    figure, axis = plt.subplots(figsize=(7.2, 5.8))
    image = axis.imshow(values, cmap="viridis", vmin=vmin, vmax=vmax)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    axis.set_xticks(range(len(DATASET_ORDER)))
    axis.set_yticks(range(len(DATASET_ORDER)))
    axis.set_xticklabels([DISPLAY_NAMES[name] for name in DATASET_ORDER], rotation=35, ha="right")
    axis.set_yticklabels([DISPLAY_NAMES[name] for name in DATASET_ORDER])
    axis.set_xlabel("Target dataset")
    axis.set_ylabel("Source training dataset")
    axis.set_title(f"{model_name.upper()} {metric.replace('_', ' ').title()}")

    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            axis.text(
                column_index,
                row_index,
                f"{values[row_index, column_index]:.3f}",
                ha="center",
                va="center",
                color=text_color(values[row_index, column_index], values, vmin, vmax),
            )

    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_heatmaps(dataframe: pd.DataFrame) -> list[Path]:
    paths = []
    for model_name in ["mamba", "gru"]:
        for metric in HEATMAP_METRICS:
            pivot = pivot_metric(dataframe, model_name, metric)
            path = FIGURES_DIR / f"phase3_{model_name}_{metric}_heatmap.png"
            plot_heatmap(pivot, model_name, metric, path)
            paths.append(path)
    return paths


def text_color(value: float, values: object, vmin: float | None = None, vmax: float | None = None) -> str:
    if vmin is None and vmax is None:
        return "white" if value < values.max() * 0.72 else "black"
    lower = float(vmin) if vmin is not None else float(pd.Series(values.ravel()).min())
    upper = float(vmax) if vmax is not None else float(pd.Series(values.ravel()).max())
    threshold = lower + ((upper - lower) * 0.62)
    return "white" if value < threshold else "black"


def save_fixed_scale_heatmaps(dataframe: pd.DataFrame) -> list[Path]:
    paths = []
    for model_name in ["mamba", "gru"]:
        for metric in HEATMAP_METRICS:
            pivot = pivot_metric(dataframe, model_name, metric)
            vmin, vmax = FIXED_HEATMAP_SCALES[metric]
            path = FIGURES_FIXED_DIR / f"phase3_{model_name}_{metric}_heatmap_fixed.png"
            plot_heatmap(pivot, model_name, metric, path, vmin=vmin, vmax=vmax)
            paths.append(path)
    return paths


def delta_pivot(dataframe: pd.DataFrame, metric: str) -> pd.DataFrame:
    wide = dataframe.pivot(
        index=["source_dataset", "target_dataset"],
        columns="model",
        values=metric,
    )
    delta = (wide["mamba"] - wide["gru"]).reset_index(name=metric)
    pivot = delta.pivot(index="source_dataset", columns="target_dataset", values=metric)
    return pivot.reindex(index=DATASET_ORDER, columns=DATASET_ORDER)


def save_delta_tables(dataframe: pd.DataFrame) -> list[Path]:
    paths = []
    for metric in HEATMAP_METRICS:
        pivot = delta_pivot(dataframe, metric)
        path = TABLES_DIR / f"phase3_delta_mamba_minus_gru_{metric}.csv"
        pivot.to_csv(path)
        paths.append(path)
    return paths


def plot_delta_heatmap(pivot: pd.DataFrame, metric: str, path: Path) -> None:
    values = pivot.to_numpy(dtype=float)
    vmin, vmax = DELTA_HEATMAP_SCALES[metric]
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    figure, axis = plt.subplots(figsize=(7.2, 5.8))
    image = axis.imshow(values, cmap="RdBu_r", norm=norm)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    axis.set_xticks(range(len(DATASET_ORDER)))
    axis.set_yticks(range(len(DATASET_ORDER)))
    axis.set_xticklabels([DISPLAY_NAMES[name] for name in DATASET_ORDER], rotation=35, ha="right")
    axis.set_yticklabels([DISPLAY_NAMES[name] for name in DATASET_ORDER])
    axis.set_xlabel("Target dataset")
    axis.set_ylabel("Source training dataset")
    axis.set_title(f"Mamba minus GRU {metric.replace('_', ' ').title()}")

    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            value = values[row_index, column_index]
            axis.text(
                column_index,
                row_index,
                f"{value:+.3f}",
                ha="center",
                va="center",
                color="white" if abs(value) > (vmax * 0.48) else "black",
            )

    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_delta_heatmaps(dataframe: pd.DataFrame) -> list[Path]:
    paths = []
    for metric in HEATMAP_METRICS:
        pivot = delta_pivot(dataframe, metric)
        path = FIGURES_FIXED_DIR / f"phase3_delta_mamba_minus_gru_{metric}_heatmap.png"
        plot_delta_heatmap(pivot, metric, path)
        paths.append(path)
    return paths


def comparison_long(dataframe: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for source_dataset in DATASET_ORDER:
        for target_dataset in DATASET_ORDER:
            subset = dataframe[
                (dataframe["source_dataset"] == source_dataset)
                & (dataframe["target_dataset"] == target_dataset)
            ]
            by_model = subset.set_index("model")
            for metric in HEATMAP_METRICS:
                gru_value = float(by_model.loc["gru", metric])
                mamba_value = float(by_model.loc["mamba", metric])
                delta = mamba_value - gru_value
                if delta > 0:
                    winner = "Mamba"
                elif delta < 0:
                    winner = "GRU"
                else:
                    winner = "Tie"
                rows.append(
                    {
                        "source_dataset": source_dataset,
                        "target_dataset": target_dataset,
                        "metric": metric,
                        "gru": gru_value,
                        "mamba": mamba_value,
                        "delta_mamba_minus_gru": delta,
                        "winner": winner,
                    }
                )
    return pd.DataFrame(rows)


def save_long_comparison(dataframe: pd.DataFrame) -> Path:
    path = TABLES_DIR / "phase3_mamba_vs_gru_long_comparison.csv"
    comparison_long(dataframe).to_csv(path, index=False)
    return path


def save_comparison_tables(dataframe: pd.DataFrame) -> list[Path]:
    paths = []
    in_domain = dataframe[dataframe["source_dataset"] == dataframe["target_dataset"]].copy()
    cross_dataset = dataframe[dataframe["source_dataset"] != dataframe["target_dataset"]].copy()

    in_domain_path = TABLES_DIR / "phase3_in_domain_performance.csv"
    cross_dataset_path = TABLES_DIR / "phase3_cross_dataset_performance.csv"
    avg_cross_path = TABLES_DIR / "phase3_average_cross_dataset_per_model.csv"
    diff_path = TABLES_DIR / "phase3_mamba_minus_gru_differences.csv"

    in_domain.to_csv(in_domain_path, index=False)
    cross_dataset.to_csv(cross_dataset_path, index=False)

    cross_dataset.groupby("model", observed=True)[METRICS].mean().reset_index().to_csv(avg_cross_path, index=False)

    difference_metrics = ["macro_f1", "macro_auroc", "macro_auprc"]
    wide = dataframe.pivot(
        index=["source_dataset", "target_dataset"],
        columns="model",
        values=difference_metrics,
    )
    difference = pd.DataFrame(index=wide.index)
    for metric in difference_metrics:
        difference[f"{metric}_mamba_minus_gru"] = wide[(metric, "mamba")] - wide[(metric, "gru")]
    difference.reset_index().to_csv(diff_path, index=False)

    paths.extend([in_domain_path, cross_dataset_path, avg_cross_path, diff_path])
    return paths


def write_text_summary(dataframe: pd.DataFrame) -> Path:
    cross_dataset = dataframe[dataframe["source_dataset"] != dataframe["target_dataset"]]
    avg_cross = cross_dataset.groupby("model", observed=True)[["macro_f1", "macro_auroc", "macro_auprc"]].mean()
    in_domain = dataframe[dataframe["source_dataset"] == dataframe["target_dataset"]]
    best_cross_f1 = cross_dataset.sort_values("macro_f1", ascending=False).iloc[0]

    lines = [
        "# Phase 3 Cross-Dataset Summary",
        "",
        "## Average Cross-Dataset Performance",
        "",
        avg_cross.to_string(),
        "",
        "## In-Domain Performance",
        "",
        in_domain[["model", "source_dataset", "macro_f1", "macro_auroc", "macro_auprc"]].to_string(index=False),
        "",
        "## Highest Cross-Dataset Macro F1",
        "",
        (
            f"{best_cross_f1['model']} trained on {best_cross_f1['source_dataset']} and tested on "
            f"{best_cross_f1['target_dataset']}: macro_f1={best_cross_f1['macro_f1']:.4f}."
        ),
        "",
    ]
    path = RESULTS_DIR / "phase3_analysis_summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_model_comparison_summary(dataframe: pd.DataFrame) -> Path:
    cross_dataset = dataframe[dataframe["source_dataset"] != dataframe["target_dataset"]]
    avg_cross = cross_dataset.groupby("model", observed=True)[HEATMAP_METRICS].mean()
    comparison = comparison_long(dataframe)
    cross_comparison = comparison[comparison["source_dataset"] != comparison["target_dataset"]]
    avg_delta = cross_comparison.groupby("metric")["delta_mamba_minus_gru"].mean()
    win_counts = comparison.groupby(["metric", "winner"]).size().unstack(fill_value=0)

    lines = [
        "# Phase 3 Mamba vs GRU Model Comparison",
        "",
        "## Average Cross-Dataset Performance",
        "",
        avg_cross.to_string(),
        "",
        "## Average Cross-Dataset Delta: Mamba Minus GRU",
        "",
        avg_delta.to_string(),
        "",
        "## Win Counts Across All 3x3 Source-Target Pairs",
        "",
        win_counts.to_string(),
        "",
        "## Short Interpretation",
        "",
        (
            "Mamba shows a small average cross-dataset advantage over GRU for macro F1, "
            "macro AUROC, and macro AUPRC. The advantage is not uniform across every "
            "source-target pair: GRU remains stronger in several CPSC2018-centered "
            "comparisons, while Mamba tends to be stronger for PTB-XL and "
            "Chapman-Shaoxing transfer settings. Overall, the Phase 3 results support "
            "a cautious interpretation that Mamba generalizes slightly better on "
            "average, but the practical difference is modest and dataset-dependent."
        ),
        "",
    ]
    path = RESULTS_DIR / "phase3_model_comparison_summary.md"
    report = "\n".join(lines)
    report = "\n".join(line.rstrip() for line in report.split("\n"))
    path.write_text(report, encoding="utf-8")
    return path


def main() -> None:
    ensure_output_dirs()
    combined = load_summaries()

    generated_paths: list[Path] = []
    combined_path = RESULTS_DIR / "phase3_combined_summary.csv"
    combined.to_csv(combined_path, index=False)
    generated_paths.append(combined_path)
    generated_paths.extend(save_pivot_tables(combined))
    generated_paths.extend(save_comparison_tables(combined))
    generated_paths.extend(save_heatmaps(combined))
    generated_paths.extend(save_fixed_scale_heatmaps(combined))
    generated_paths.extend(save_delta_tables(combined))
    generated_paths.extend(save_delta_heatmaps(combined))
    generated_paths.append(save_long_comparison(combined))
    generated_paths.append(write_text_summary(combined))
    generated_paths.append(write_model_comparison_summary(combined))

    print("Generated files:")
    for path in generated_paths:
        print(path)


if __name__ == "__main__":
    main()
