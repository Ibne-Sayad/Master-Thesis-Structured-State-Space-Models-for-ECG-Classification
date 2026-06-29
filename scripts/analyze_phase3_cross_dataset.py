"""Analyze Phase 3 cross-dataset Mamba and GRU evaluation outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


RESULTS_DIR = Path("results/phase3_cross_dataset")
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

INPUT_FILES = {
    "mamba": RESULTS_DIR / "mamba_summary.csv",
    "gru": RESULTS_DIR / "gru_summary.csv",
}

DATASET_ORDER = ["ptbxl", "cpsc2018", "chapman_shaoxing"]
METRICS = ["macro_f1", "micro_f1", "macro_auroc", "macro_auprc", "loss"]
HEATMAP_METRICS = ["macro_f1", "macro_auroc", "macro_auprc"]
DISPLAY_NAMES = {
    "ptbxl": "PTB-XL",
    "cpsc2018": "CPSC2018",
    "chapman_shaoxing": "Chapman-Shaoxing",
}


def ensure_output_dirs() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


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


def plot_heatmap(pivot: pd.DataFrame, model_name: str, metric: str, path: Path) -> None:
    values = pivot.to_numpy(dtype=float)
    figure, axis = plt.subplots(figsize=(7.2, 5.8))
    image = axis.imshow(values, cmap="viridis")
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
                color="white" if values[row_index, column_index] < values.max() * 0.72 else "black",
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
    generated_paths.append(write_text_summary(combined))

    print("Generated files:")
    for path in generated_paths:
        print(path)


if __name__ == "__main__":
    main()
