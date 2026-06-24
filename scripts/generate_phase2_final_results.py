#!/usr/bin/env python
"""
Generate final Phase 2 results: summary CSVs and metric plots.
"""

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Set style
plt.style.use("seaborn-v0_8-darkgrid")

# Paths
RESULTS_DIR = Path("results/architecture_search")
PHASE2_FINAL_DIR = Path("results/phase2_final")
FIGURES_DIR = PHASE2_FINAL_DIR / "figures"

# Create output directory
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def add_bar_labels(ax):
    ymax = ax.get_ylim()[1]
    offset = ymax * 0.01

    for container in ax.containers:
        for bar in container:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + offset,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=10,
            )

# Read all test_metrics.json files
metrics_data = {
    "ptbxl": {
        "gru_h128_l3": RESULTS_DIR / "ptbxl" / "gru_h128_l3" / "test_metrics.json",
        "mamba_d128_l6": RESULTS_DIR / "ptbxl" / "mamba_d128_l6" / "test_metrics.json",
    },
    "chapman_shaoxing": {
        "gru_h128_l3": RESULTS_DIR / "chapman_shaoxing" / "gru_h128_l3" / "test_metrics.json",
        "mamba_d128_l6_s16": RESULTS_DIR / "chapman_shaoxing" / "mamba_d128_l6_s16" / "test_metrics.json",
    },
    "cpsc2018": {
        "gru_h128_l3": RESULTS_DIR / "cpsc2018" / "gru_h128_l3" / "test_metrics.json",
        "mamba_d128_l6_s16": RESULTS_DIR / "cpsc2018" / "mamba_d128_l6_s16" / "test_metrics.json",
    },
}

# Load all metrics
all_metrics = {}
for dataset, models in metrics_data.items():
    all_metrics[dataset] = {}
    for model_name, path in models.items():
        with open(path) as f:
            all_metrics[dataset][model_name] = json.load(f)

print("Loaded all test metrics")

# ============================================================================
# TASK 1: Generate phase2_selected_models_summary.csv
# ============================================================================

summary_records = []
for dataset in ["ptbxl", "chapman_shaoxing", "cpsc2018"]:
    for model_name, metrics in all_metrics[dataset].items():
        record = {
            "dataset": dataset,
            "model": metrics["model"],
            "experiment_name": metrics["experiment_name"],
            "macro_f1": metrics["test_macro_f1"],
            "micro_f1": metrics["test_micro_f1"],
            "macro_auroc": metrics["test_macro_auroc"],
            "macro_auprc": metrics["test_macro_auprc"],
            "test_loss": metrics["test_loss"],
            "best_epoch": metrics["best_epoch"],
        }
        summary_records.append(record)

summary_df = pd.DataFrame(summary_records)
summary_df = summary_df.sort_values(["dataset", "model"])
summary_path = PHASE2_FINAL_DIR / "phase2_selected_models_summary.csv"
summary_df.to_csv(summary_path, index=False)
print(f"Generated {summary_path}")
print(summary_df.to_string())

# ============================================================================
# TASK 2: Generate phase2_gru_vs_mamba_comparison.csv
# ============================================================================

comparison_records = []
for dataset in ["ptbxl", "chapman_shaoxing", "cpsc2018"]:
    gru_metrics = all_metrics[dataset]["gru_h128_l3"]

    # Get mamba model name (varies by dataset)
    mamba_key = "mamba_d128_l6" if dataset == "ptbxl" else "mamba_d128_l6_s16"
    mamba_metrics = all_metrics[dataset][mamba_key]

    record = {
        "dataset": dataset,
        "gru_macro_f1": gru_metrics["test_macro_f1"],
        "mamba_macro_f1": mamba_metrics["test_macro_f1"],
        "f1_diff": mamba_metrics["test_macro_f1"] - gru_metrics["test_macro_f1"],
        "f1_improvement": ((mamba_metrics["test_macro_f1"] - gru_metrics["test_macro_f1"]) / gru_metrics["test_macro_f1"] * 100),
        "gru_macro_auroc": gru_metrics["test_macro_auroc"],
        "mamba_macro_auroc": mamba_metrics["test_macro_auroc"],
        "auroc_diff": mamba_metrics["test_macro_auroc"] - gru_metrics["test_macro_auroc"],
        "auroc_improvement": ((mamba_metrics["test_macro_auroc"] - gru_metrics["test_macro_auroc"]) / gru_metrics["test_macro_auroc"] * 100),
        "gru_macro_auprc": gru_metrics["test_macro_auprc"],
        "mamba_macro_auprc": mamba_metrics["test_macro_auprc"],
        "auprc_diff": mamba_metrics["test_macro_auprc"] - gru_metrics["test_macro_auprc"],
        "auprc_improvement": ((mamba_metrics["test_macro_auprc"] - gru_metrics["test_macro_auprc"]) / gru_metrics["test_macro_auprc"] * 100),
    }
    comparison_records.append(record)

comparison_df = pd.DataFrame(comparison_records)
comparison_path = PHASE2_FINAL_DIR / "phase2_gru_vs_mamba_comparison.csv"
comparison_df.to_csv(comparison_path, index=False)
print(f"\nGenerated {comparison_path}")
print(comparison_df.to_string())

# ============================================================================
# TASK 3: Generate metric comparison plots
# ============================================================================

# Prepare data for plotting
datasets = ["ptbxl", "chapman_shaoxing", "cpsc2018"]
gru_f1 = []
mamba_f1 = []
gru_auroc = []
mamba_auroc = []
gru_auprc = []
mamba_auprc = []

for dataset in datasets:
    gru_metrics = all_metrics[dataset]["gru_h128_l3"]
    mamba_key = "mamba_d128_l6" if dataset == "ptbxl" else "mamba_d128_l6_s16"
    mamba_metrics = all_metrics[dataset][mamba_key]

    gru_f1.append(gru_metrics["test_macro_f1"])
    mamba_f1.append(mamba_metrics["test_macro_f1"])

    gru_auroc.append(gru_metrics["test_macro_auroc"])
    mamba_auroc.append(mamba_metrics["test_macro_auroc"])

    gru_auprc.append(gru_metrics["test_macro_auprc"])
    mamba_auprc.append(mamba_metrics["test_macro_auprc"])

# Plot 1: Macro F1 by Dataset
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(datasets))
width = 0.35
ax.bar(x - width/2, gru_f1, width, label="GRU (h128_l3)", alpha=0.8, color="#1f77b4")
ax.bar(x + width/2, mamba_f1, width, label="Mamba (d128_l6)", alpha=0.8, color="#ff7f0e")
ax.set_ylabel("Macro F1", fontsize=12, fontweight="bold")
ax.set_title("Phase 2: Macro F1 Score by Dataset", fontsize=14, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([d.replace("_", " ").title() for d in datasets])
ax.legend(fontsize=11)
ax.grid(axis="y", alpha=0.3)
add_bar_labels(ax)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "phase2_macro_f1_by_dataset.png", dpi=300, bbox_inches="tight")
print("Generated phase2_macro_f1_by_dataset.png")
plt.close()

# Plot 2: AUROC by Dataset
fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(x - width/2, gru_auroc, width, label="GRU (h128_l3)", alpha=0.8, color="#1f77b4")
ax.bar(x + width/2, mamba_auroc, width, label="Mamba (d128_l6)", alpha=0.8, color="#ff7f0e")
ax.set_ylabel("Macro AUROC", fontsize=12, fontweight="bold")
ax.set_title("Phase 2: Macro AUROC by Dataset", fontsize=14, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([d.replace("_", " ").title() for d in datasets])
ax.legend(fontsize=11)
ax.grid(axis="y", alpha=0.3)
add_bar_labels(ax)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "phase2_auroc_by_dataset.png", dpi=300, bbox_inches="tight")
print("Generated phase2_auroc_by_dataset.png")
plt.close()

# Plot 3: AUPRC by Dataset
fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(x - width/2, gru_auprc, width, label="GRU (h128_l3)", alpha=0.8, color="#1f77b4")
ax.bar(x + width/2, mamba_auprc, width, label="Mamba (d128_l6)", alpha=0.8, color="#ff7f0e")
ax.set_ylabel("Macro AUPRC", fontsize=12, fontweight="bold")
ax.set_title("Phase 2: Macro AUPRC by Dataset", fontsize=14, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([d.replace("_", " ").title() for d in datasets])
ax.legend(fontsize=11)
ax.grid(axis="y", alpha=0.3)
add_bar_labels(ax)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "phase2_auprc_by_dataset.png", dpi=300, bbox_inches="tight")
print("Generated phase2_auprc_by_dataset.png")
plt.close()

# Plot 4: All metrics comparison (heatmap-style)
metrics_names = ["Macro F1", "Macro AUROC", "Macro AUPRC"]
gru_values = [
    np.mean(gru_f1),
    np.mean(gru_auroc),
    np.mean(gru_auprc),
]
mamba_values = [
    np.mean(mamba_f1),
    np.mean(mamba_auroc),
    np.mean(mamba_auprc),
]

fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(metrics_names))
ax.bar(x - width/2, gru_values, width, label="GRU (h128_l3)", alpha=0.8, color="#1f77b4")
ax.bar(x + width/2, mamba_values, width, label="Mamba (d128_l6)", alpha=0.8, color="#ff7f0e")
ax.set_ylabel("Score", fontsize=12, fontweight="bold")
ax.set_title("Phase 2: Average Performance Across All Datasets", fontsize=14, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(metrics_names)
ax.legend(fontsize=11)
ax.grid(axis="y", alpha=0.3)
ax.set_ylim([0, 1.0])
add_bar_labels(ax)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "phase2_gru_vs_mamba_all_metrics.png", dpi=300, bbox_inches="tight")
print("Generated phase2_gru_vs_mamba_all_metrics.png")
plt.close()

# ============================================================================
# TASK 4: Generate phase2_results_report.md
# ============================================================================


def fmt(value: float) -> str:
    return f"{value:.4f}"


def pct(value: float) -> str:
    return f"{value:+.2f}%"


best_by_dataset = (
    summary_df.sort_values(["dataset", "macro_f1", "macro_auroc"], ascending=[True, False, False])
    .groupby("dataset", as_index=False)
    .first()
)

report_lines = [
    "# Phase 2 Final In-Domain Results",
    "",
    "Phase 2 in-domain evaluation is complete for the final selected GRU and Mamba architectures.",
    "",
    "## Final Result Table",
    "",
    "| Dataset | Model | Experiment | Macro F1 | Micro F1 | Macro AUROC | Macro AUPRC | Test Loss | Best Epoch |",
    "|---|---|---|---:|---:|---:|---:|---:|---:|",
]

for _, row in summary_df.iterrows():
    report_lines.append(
        "| "
        f"{row['dataset']} | {row['model']} | {row['experiment_name']} | "
        f"{fmt(row['macro_f1'])} | {fmt(row['micro_f1'])} | "
        f"{fmt(row['macro_auroc'])} | {fmt(row['macro_auprc'])} | "
        f"{fmt(row['test_loss'])} | {int(row['best_epoch'])} |"
    )

report_lines.extend(
    [
        "",
        "## GRU vs Mamba Comparison",
        "",
        "| Dataset | GRU Macro F1 | Mamba Macro F1 | F1 Diff | F1 Improvement | GRU AUROC | Mamba AUROC | AUROC Diff | GRU AUPRC | Mamba AUPRC | AUPRC Diff |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
)

for _, row in comparison_df.iterrows():
    report_lines.append(
        "| "
        f"{row['dataset']} | {fmt(row['gru_macro_f1'])} | {fmt(row['mamba_macro_f1'])} | "
        f"{fmt(row['f1_diff'])} | {pct(row['f1_improvement'])} | "
        f"{fmt(row['gru_macro_auroc'])} | {fmt(row['mamba_macro_auroc'])} | "
        f"{fmt(row['auroc_diff'])} | {fmt(row['gru_macro_auprc'])} | "
        f"{fmt(row['mamba_macro_auprc'])} | {fmt(row['auprc_diff'])} |"
    )

report_lines.extend(
    [
        "",
        "## Best Model per Dataset",
        "",
        "| Dataset | Best Model | Experiment | Macro F1 | Macro AUROC | Macro AUPRC |",
        "|---|---|---|---:|---:|---:|",
    ]
)

for _, row in best_by_dataset.iterrows():
    report_lines.append(
        "| "
        f"{row['dataset']} | {row['model']} | {row['experiment_name']} | "
        f"{fmt(row['macro_f1'])} | {fmt(row['macro_auroc'])} | {fmt(row['macro_auprc'])} |"
    )

avg_gru_f1 = float(np.mean(gru_f1))
avg_mamba_f1 = float(np.mean(mamba_f1))
avg_gru_auroc = float(np.mean(gru_auroc))
avg_mamba_auroc = float(np.mean(mamba_auroc))
avg_gru_auprc = float(np.mean(gru_auprc))
avg_mamba_auprc = float(np.mean(mamba_auprc))

report_lines.extend(
    [
        "",
        "## Short Interpretation",
        "",
        (
            f"Across datasets, Mamba averages {fmt(avg_mamba_f1)} macro F1 versus "
            f"{fmt(avg_gru_f1)} for GRU. Mamba is strongest on PTB-XL and Chapman-Shaoxing "
            "by macro F1, while GRU is stronger on CPSC2018."
        ),
        "",
        (
            f"Average macro AUROC is {fmt(avg_mamba_auroc)} for Mamba and "
            f"{fmt(avg_gru_auroc)} for GRU. Average macro AUPRC is "
            f"{fmt(avg_mamba_auprc)} for Mamba and {fmt(avg_gru_auprc)} for GRU."
        ),
        "",
        "The next step is Phase 3 cross-dataset zero-shot evaluation.",
        "",
    ]
)

report_path = PHASE2_FINAL_DIR / "phase2_results_report.md"
report_path.write_text("\n".join(report_lines), encoding="utf-8")
print(f"Generated {report_path}")

print("\n" + "="*70)
print("All Phase 2 summary files, plots, and report generated successfully!")
print("="*70)
