"""Verify PTB-XL architecture artifacts and plot validation-only metrics.

This script reads existing configuration, checkpoint, and history artifacts. It
does not import the training workflow, evaluate checkpoints, or modify any
experiment artifact.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SEARCH_ROOT = REPOSITORY_ROOT / "results" / "architecture_search" / "ptbxl"
FIGURE_PATH = SEARCH_ROOT / "figures" / "validation_architecture_comparison_verified.png"
CSV_PATH = SEARCH_ROOT / "validation_architecture_comparison_verified.csv"
TOLERANCE = 1e-9

INCLUDED_CONFIGURATIONS = {
    "gru": [
        ("gru_h64_l1", "h64/l1"),
        ("gru_h128_l2", "h128/l2"),
        ("gru_h128_l3", "h128/l3"),
        ("gru_h256_l2", "h256/l2"),
        ("gru_h256_l3", "h256/l3"),
    ],
    "mamba": [
        ("mamba_d128_l4_s32", "d128/l4/s32"),
        ("mamba_d128_l6", "d128/l6/s16"),
        ("mamba_d256_l4", "d256/l4/s16"),
    ],
}

EXCLUDED_CONFIGURATIONS = {
    "mamba_d64_l2": "only one recorded training epoch; not comparable with the verified runs",
    "mamba_d128_l4": "checkpoint, history, and configuration metadata are internally inconsistent",
}

REQUIRED_FILES = ("config_used.yaml", "best.pt", "history.json")
CSV_COLUMNS = (
    "model",
    "configuration",
    "display_label",
    "best_epoch",
    "completed_epochs",
    "validation_macro_f1",
    "validation_macro_auroc",
    "checkpoint_path",
    "history_path",
    "configuration_path",
    "verification_status",
)


@dataclass(frozen=True)
class VerifiedConfiguration:
    model: str
    configuration: str
    display_label: str
    best_epoch: int
    completed_epochs: int
    validation_macro_f1: float
    validation_macro_auroc: float
    checkpoint_path: Path
    history_path: Path
    configuration_path: Path

    def csv_row(self) -> dict[str, str | int | float]:
        return {
            "model": self.model,
            "configuration": self.configuration,
            "display_label": self.display_label,
            "best_epoch": self.best_epoch,
            "completed_epochs": self.completed_epochs,
            "validation_macro_f1": self.validation_macro_f1,
            "validation_macro_auroc": self.validation_macro_auroc,
            "checkpoint_path": repository_relative(self.checkpoint_path),
            "history_path": repository_relative(self.history_path),
            "configuration_path": repository_relative(self.configuration_path),
            "verification_status": "verified: checkpoint, configuration, and history agree",
        }


def repository_relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPOSITORY_ROOT).as_posix()
    except ValueError as exc:
        raise ValueError(f"Path resolves outside repository: {resolved}") from exc


def configuration_directory(configuration: str) -> Path:
    path = (SEARCH_ROOT / configuration).resolve()
    try:
        path.relative_to(SEARCH_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"Unsafe configuration path: {path}") from exc
    return path


def require_source_files(configuration: str) -> dict[str, Path]:
    directory = configuration_directory(configuration)
    paths = {name: directory / name for name in REQUIRED_FILES}
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"Configuration: {configuration}\n"
                f"Missing file: {name}\n"
                f"Expected path: {path}"
            )
    return paths


def load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected checkpoint dictionary: {path}")
    return checkpoint


def load_artifacts(configuration: str) -> tuple[dict[str, Path], dict, list[dict], dict]:
    paths = require_source_files(configuration)
    with paths["config_used.yaml"].open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    with paths["history.json"].open("r", encoding="utf-8") as file:
        history = json.load(file)
    checkpoint = load_checkpoint(paths["best.pt"])
    if not isinstance(config, dict) or not isinstance(history, list):
        raise TypeError(f"Unexpected artifact structure for {configuration}")
    return paths, config, history, checkpoint


def metric_difference(checkpoint_value: float, history_value: float) -> float:
    return float(checkpoint_value) - float(history_value)


def verify_configuration(model: str, configuration: str, display_label: str) -> VerifiedConfiguration:
    paths, config, history, checkpoint = load_artifacts(configuration)
    problems: list[str] = []

    if not history:
        problems.append("history.json contains no epochs")
    epoch_values = [record.get("epoch") for record in history]
    if epoch_values != list(range(1, len(history) + 1)):
        problems.append(f"history epochs are not contiguous from 1: {epoch_values}")

    checkpoint_model = checkpoint.get("model_name")
    if checkpoint_model != model:
        problems.append(f"checkpoint model_name={checkpoint_model!r}, expected {model!r}")
    checkpoint_experiment = checkpoint.get("experiment_name")
    if checkpoint_experiment != configuration:
        problems.append(
            f"checkpoint experiment_name={checkpoint_experiment!r}, expected {configuration!r}"
        )

    configured_architecture = config.get("models", {}).get(model)
    checkpoint_architecture = checkpoint.get("config", {}).get("models", {}).get(model)
    if configured_architecture != checkpoint_architecture:
        problems.append(
            "architecture mismatch:\n"
            f"  config_used.yaml: {configured_architecture}\n"
            f"  best.pt config:  {checkpoint_architecture}"
        )

    best_epoch = checkpoint.get("epoch")
    history_record = next((record for record in history if record.get("epoch") == best_epoch), None)
    checkpoint_metrics = checkpoint.get("val_metrics", {})
    required_metrics = ("macro_f1", "macro_auroc")
    for metric in required_metrics:
        if metric not in checkpoint_metrics:
            problems.append(f"best.pt val_metrics is missing {metric}")
    if history_record is None:
        problems.append(f"checkpoint epoch {best_epoch!r} does not exist in history.json")
    else:
        for metric in required_metrics:
            history_key = f"val_{metric}"
            if metric not in checkpoint_metrics or history_key not in history_record:
                if history_key not in history_record:
                    problems.append(f"history epoch {best_epoch} is missing {history_key}")
                continue
            checkpoint_value = float(checkpoint_metrics[metric])
            history_value = float(history_record[history_key])
            if not math.isclose(checkpoint_value, history_value, rel_tol=0.0, abs_tol=TOLERANCE):
                problems.append(
                    f"{metric} mismatch at checkpoint epoch {best_epoch}:\n"
                    f"  checkpoint validation metrics: {checkpoint_metrics}\n"
                    f"  history validation metrics: "
                    f"macro_f1={history_record.get('val_macro_f1')}, "
                    f"macro_auroc={history_record.get('val_macro_auroc')}\n"
                    f"  difference ({metric}): "
                    f"{metric_difference(checkpoint_value, history_value)}"
                )

    if problems:
        raise ValueError(
            f"Verification failed for intended included configuration {configuration}:\n"
            + "\n".join(f"- {problem}" for problem in problems)
        )

    return VerifiedConfiguration(
        model=model,
        configuration=configuration,
        display_label=display_label,
        best_epoch=int(best_epoch),
        completed_epochs=len(history),
        validation_macro_f1=float(checkpoint_metrics["macro_f1"]),
        validation_macro_auroc=float(checkpoint_metrics["macro_auroc"]),
        checkpoint_path=paths["best.pt"],
        history_path=paths["history.json"],
        configuration_path=paths["config_used.yaml"],
    )


def inspect_excluded_configuration(configuration: str, reason: str) -> str:
    _, config, history, checkpoint = load_artifacts(configuration)
    model = checkpoint.get("model_name", "mamba")
    configured_architecture = config.get("models", {}).get(model)
    checkpoint_architecture = checkpoint.get("config", {}).get("models", {}).get(model)
    best_epoch = checkpoint.get("epoch")
    history_record = next((record for record in history if record.get("epoch") == best_epoch), None)
    checkpoint_metrics = checkpoint.get("val_metrics", {})

    details = [
        f"{configuration}: excluded — {reason}",
        f"  completed_epochs={len(history)}, checkpoint_epoch={best_epoch}",
    ]
    if configured_architecture != checkpoint_architecture:
        details.append(f"  config architecture={configured_architecture}")
        details.append(f"  checkpoint architecture={checkpoint_architecture}")
    if history_record is not None:
        for metric in ("macro_f1", "macro_auroc"):
            history_value = history_record.get(f"val_{metric}")
            checkpoint_value = checkpoint_metrics.get(metric)
            if checkpoint_value is not None and history_value is not None and not math.isclose(
                float(checkpoint_value), float(history_value), rel_tol=0.0, abs_tol=TOLERANCE
            ):
                details.append(
                    f"  {metric} mismatch: checkpoint={checkpoint_value}, "
                    f"history={history_value}, "
                    f"difference={metric_difference(float(checkpoint_value), float(history_value))}"
                )
    return "\n".join(details)


def verify_all() -> tuple[list[VerifiedConfiguration], list[str]]:
    verified: list[VerifiedConfiguration] = []
    for model, configurations in INCLUDED_CONFIGURATIONS.items():
        for configuration, display_label in configurations:
            verified.append(verify_configuration(model, configuration, display_label))

    epoch_counts = {item.completed_epochs for item in verified}
    if len(epoch_counts) != 1:
        raise ValueError(
            "Intended included configurations do not have comparable completed epoch counts: "
            f"{sorted(epoch_counts)}"
        )

    excluded = [
        inspect_excluded_configuration(configuration, reason)
        for configuration, reason in EXCLUDED_CONFIGURATIONS.items()
    ]
    return verified, excluded


def refuse_existing_outputs() -> None:
    existing = [path for path in (FIGURE_PATH, CSV_PATH) if path.exists()]
    if existing:
        formatted = "\n".join(str(path) for path in existing)
        raise FileExistsError(
            "Refusing to overwrite existing output file(s):\n"
            f"{formatted}\n"
            "Review or relocate the existing outputs before rerunning."
        )


def write_csv(configurations: list[VerifiedConfiguration]) -> None:
    with CSV_PATH.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(configuration.csv_row() for configuration in configurations)


def plot_panel(axis: plt.Axes, configurations: list[VerifiedConfiguration], title: str) -> None:
    positions = list(range(len(configurations)))
    width = 0.34
    f1_values = [item.validation_macro_f1 for item in configurations]
    auroc_values = [item.validation_macro_auroc for item in configurations]

    f1_bars = axis.bar(
        [position - width / 2 for position in positions],
        f1_values,
        width,
        color="#4C78A8",
        label="Validation Macro-F1",
        zorder=3,
    )
    auroc_bars = axis.bar(
        [position + width / 2 for position in positions],
        auroc_values,
        width,
        color="#E17C05",
        label="Validation Macro-AUROC",
        zorder=3,
    )

    axis.set_title(title, fontsize=12, pad=10)
    axis.set_xticks(positions, [item.display_label for item in configurations])
    axis.set_ylim(0.45, 0.95)
    axis.set_yticks([0.45 + 0.05 * index for index in range(11)])
    axis.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35, zorder=0)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(axis="x", labelrotation=0, labelsize=9)

    for bars in (f1_bars, auroc_bars):
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)


def write_figure(configurations: list[VerifiedConfiguration]) -> None:
    by_model = {
        model: [item for item in configurations if item.model == model]
        for model in INCLUDED_CONFIGURATIONS
    }
    style = {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.size": 10,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#222222",
        "xtick.color": "#222222",
        "ytick.color": "#222222",
    }
    with plt.rc_context(style):
        figure = plt.figure(figsize=(12.0, 5.6), layout="constrained")
        grid = figure.add_gridspec(2, 2, height_ratios=(1.0, 0.08))
        gru_axis = figure.add_subplot(grid[0, 0])
        mamba_axis = figure.add_subplot(grid[0, 1], sharey=gru_axis)
        legend_axis = figure.add_subplot(grid[1, :])

        plot_panel(gru_axis, by_model["gru"], "GRU configurations")
        plot_panel(mamba_axis, by_model["mamba"], "Mamba configurations")
        gru_axis.set_ylabel("Score")
        mamba_axis.tick_params(axis="y", labelleft=False)

        handles, labels = gru_axis.get_legend_handles_labels()
        legend_axis.axis("off")
        legend_axis.legend(handles, labels, loc="center", ncols=2, frameon=False)

        figure.savefig(FIGURE_PATH, dpi=300, facecolor="white")
        plt.close(figure)


def print_summary(
    configurations: list[VerifiedConfiguration], excluded_summaries: list[str]
) -> None:
    print("Verified included configurations:")
    for item in configurations:
        print(
            f"  {item.configuration}: epochs={item.completed_epochs}, "
            f"best_epoch={item.best_epoch}, "
            f"validation_macro_f1={item.validation_macro_f1}, "
            f"validation_macro_auroc={item.validation_macro_auroc}"
        )
    print("Excluded configurations:")
    for summary in excluded_summaries:
        print(f"  {summary}")
    print("Outputs:")
    print(f"  {FIGURE_PATH}")
    print(f"  {CSV_PATH}")
    print("All plotted values were read directly from repository checkpoint/history artifacts.")


def main() -> None:
    refuse_existing_outputs()
    configurations, excluded_summaries = verify_all()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_csv(configurations)
    write_figure(configurations)
    print_summary(configurations, excluded_summaries)


if __name__ == "__main__":
    main()
