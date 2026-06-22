"""Aggregate Phase 2 ECG results and create comparison figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


INCLUDED_MODELS = ["rnn", "gru", "lstm", "resnet1d", "patchtst", "mamba"]
DATASET_ORDER = ["ptbxl", "chapman_shaoxing", "cpsc2018"]
METRIC_COLUMNS = ["macro_f1", "micro_f1", "macro_auroc", "macro_auprc", "test_loss"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate Phase 2 result metrics and figures.")
    parser.add_argument("--run-root", default="runs/phase2")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--models", nargs="+", default=INCLUDED_MODELS)
    return parser.parse_args()


def metric_value(metrics: dict, name: str) -> float | None:
    return metrics.get(f"test_{name}", metrics.get(name))


def read_metric_file(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        metrics = json.load(file)

    model = metrics.get("model") or path.parent.name
    experiment_name = metrics.get("experiment_name") or path.parent.name
    dataset = metrics.get("dataset") or path.parent.parent.name
    return {
        "dataset": dataset,
        "model": model,
        "experiment_name": experiment_name,
        "best_epoch": metrics.get("best_epoch"),
        "macro_f1": metric_value(metrics, "macro_f1"),
        "micro_f1": metric_value(metrics, "micro_f1"),
        "macro_auroc": metric_value(metrics, "macro_auroc"),
        "macro_auprc": metric_value(metrics, "macro_auprc"),
        "test_loss": metric_value(metrics, "loss"),
        "metrics_path": str(path),
    }


def collect_results(run_root: Path, included_models: list[str]) -> pd.DataFrame:
    rows = []
    for path in sorted(run_root.rglob("test_metrics.json")):
        row = read_metric_file(path)
        if row["model"] in included_models:
            rows.append(row)

    if not rows:
        raise FileNotFoundError(f"No matching test_metrics.json files found under {run_root}")

    dataframe = pd.DataFrame(rows)
    dataframe["dataset"] = pd.Categorical(dataframe["dataset"], categories=DATASET_ORDER, ordered=True)
    dataframe["model"] = pd.Categorical(dataframe["model"], categories=included_models, ordered=True)
    dataframe = dataframe.sort_values(["dataset", "model", "experiment_name"]).reset_index(drop=True)
    return dataframe


def write_tables(dataframe: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    ranking = dataframe.sort_values("macro_f1", ascending=False).reset_index(drop=True)
    summary_path = output_dir / "phase2_results_summary.csv"
    ranking_path = output_dir / "phase2_results_ranking.csv"
    workbook_path = output_dir / "phase2_results_summary.xlsx"

    dataframe.to_csv(summary_path, index=False)
    ranking.to_csv(ranking_path, index=False)
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        dataframe.to_excel(writer, sheet_name="summary", index=False)
        ranking.to_excel(writer, sheet_name="ranking_macro_f1", index=False)

    return ranking


def plot_grouped_bars(dataframe: pd.DataFrame, metric: str, ylabel: str, title: str, output_path: Path) -> None:
    pivot = dataframe.pivot(index="dataset", columns="experiment_name", values=metric).reindex(DATASET_ORDER)
    ordered_columns = [model for model in INCLUDED_MODELS if model in pivot.columns]
    ordered_columns.extend(column for column in pivot.columns if column not in ordered_columns)
    pivot = pivot[ordered_columns]

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=160)
    pivot.plot(kind="bar", ax=ax, width=0.82)
    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel("Dataset", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(title="Experiment", ncols=3, fontsize=9, title_fontsize=10)
    ax.tick_params(axis="x", rotation=0)

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.3f",
            fontsize=7,
            padding=2,
            rotation=90,
        )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def write_figures(dataframe: pd.DataFrame, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_grouped_bars(
        dataframe,
        metric="macro_f1",
        ylabel="Macro F1",
        title="Phase 2 Macro F1 Comparison",
        output_path=figures_dir / "macro_f1_comparison.png",
    )
    plot_grouped_bars(
        dataframe,
        metric="macro_auroc",
        ylabel="Macro AUROC",
        title="Phase 2 Macro AUROC Comparison",
        output_path=figures_dir / "auroc_comparison.png",
    )
    plot_grouped_bars(
        dataframe,
        metric="macro_auprc",
        ylabel="Macro AUPRC",
        title="Phase 2 Macro AUPRC Comparison",
        output_path=figures_dir / "auprc_comparison.png",
    )


def print_best_models(dataframe: pd.DataFrame) -> None:
    best_metrics = {
        "Macro F1": "macro_f1",
        "AUROC": "macro_auroc",
        "AUPRC": "macro_auprc",
    }
    for label, column in best_metrics.items():
        print(f"\nBest model per dataset by {label}:")
        for dataset, group in dataframe.groupby("dataset", observed=True):
            best_row = group.loc[group[column].idxmax()]
            print(f"  {dataset}: {best_row['experiment_name']} ({best_row[column]:.4f})")


def main() -> None:
    args = parse_args()
    run_root = Path(args.run_root)
    output_dir = Path(args.output_dir)
    figures_dir = output_dir / "figures"

    dataframe = collect_results(run_root, args.models)
    ranking = write_tables(dataframe, output_dir)
    write_figures(dataframe, figures_dir)

    print(f"Wrote {output_dir / 'phase2_results_summary.csv'}")
    print(f"Wrote {output_dir / 'phase2_results_summary.xlsx'}")
    print(f"Wrote figures to {figures_dir}")
    print_best_models(dataframe)
    print("\nRanking by Macro F1:")
    print(ranking[["dataset", "model", "experiment_name", "macro_f1", "macro_auroc", "macro_auprc", "test_loss"]].to_string(index=False))


if __name__ == "__main__":
    main()
