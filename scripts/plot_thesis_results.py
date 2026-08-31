"""Generate thesis-quality figures from consolidated result tables."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.text import Text  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.thesis_results_common import (  # noqa: E402
    BASE_MODEL_ORDER,
    DATASET_NAMES,
    DATASET_ORDER,
    FIGURES_DIR,
    HYBRID_MODEL_ORDER,
    IN_DOMAIN_MODEL_ORDER,
    METRIC_NAMES,
    MODEL_COLORS,
    MODEL_NAMES,
    PROJECT_ROOT,
    TABLES_DIR,
    ZERO_SHOT_MODEL_ORDER,
    direction_name,
    ensure_output_directories,
    external_directions,
)


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 14,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def load_table(filename: str) -> pd.DataFrame:
    path = TABLES_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing consolidated table: {path}")
    return pd.read_csv(path)


def save_figure(
    figure: plt.Figure,
    stem: str,
    output_dir: Path = FIGURES_DIR,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for extension in ("pdf", "svg", "png"):
        path = output_dir / f"{stem}.{extension}"
        options = {"dpi": 400} if extension == "png" else {}
        figure.savefig(path, bbox_inches="tight", **options)
        outputs.append(path)
    plt.close(figure)
    return outputs


def metric_axis(axis: plt.Axes, metric: str) -> None:
    axis.set_ylabel(METRIC_NAMES[metric])
    axis.set_ylim(0.0, 1.0)
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.8)
    axis.set_axisbelow(True)


def grouped_bars(
    axis: plt.Axes,
    frame: pd.DataFrame,
    categories: tuple[str, ...],
    models: tuple[str, ...],
    metric: str,
    category_column: str,
) -> None:
    positions = np.arange(len(categories), dtype=float)
    width = min(0.8 / len(models), 0.22)
    offsets = (np.arange(len(models)) - ((len(models) - 1) / 2)) * width
    for offset, model in zip(offsets, models, strict=True):
        subset = frame[frame["model"] == model].set_index(category_column)
        values = [float(subset.loc[category, metric]) for category in categories]
        axis.bar(
            positions + offset,
            values,
            width=width * 0.92,
            color=MODEL_COLORS[model],
            label=MODEL_NAMES[model],
            edgecolor="white",
            linewidth=0.4,
        )
    axis.set_xticks(positions)


def plot_in_domain() -> list[Path]:
    data = load_table("in_domain_results.csv")
    data = data[data["model"].isin(IN_DOMAIN_MODEL_ORDER)].copy()
    figure, axes = plt.subplots(1, 2, figsize=(14.5, 5.7), sharey=True)
    for axis, metric in zip(axes, ("macro_f1", "macro_auroc"), strict=True):
        grouped_bars(axis, data, DATASET_ORDER, IN_DOMAIN_MODEL_ORDER, metric, "dataset")
        axis.set_xticklabels([DATASET_NAMES[name] for name in DATASET_ORDER])
        axis.set_title(METRIC_NAMES[metric])
        metric_axis(axis, metric)
    figure.suptitle("In-domain architecture comparison")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=4, frameon=False)
    figure.subplots_adjust(top=0.78, bottom=0.13, left=0.07, right=0.99, wspace=0.12)
    return save_figure(figure, "01_in_domain_architecture_comparison")


def plot_zero_shot_heatmaps() -> list[Path]:
    data = load_table("zero_shot_results.csv")
    figure, axes = plt.subplots(2, 3, figsize=(13.8, 8.8), sharex=True, sharey=True)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#EEEEEE")
    metric_ranges = {
        "macro_f1": (0.20, 0.40),
        "macro_auroc": (0.65, 0.85),
    }
    row_images = {}
    for row_index, metric in enumerate(("macro_f1", "macro_auroc")):
        vmin, vmax = metric_ranges[metric]
        for column_index, model in enumerate(BASE_MODEL_ORDER):
            axis = axes[row_index, column_index]
            subset = data[data["model"] == model]
            matrix = np.full((3, 3), np.nan)
            for record in subset.itertuples():
                source_index = DATASET_ORDER.index(record.source_dataset)
                target_index = DATASET_ORDER.index(record.target_dataset)
                matrix[source_index, target_index] = float(getattr(record, metric))
            image = axis.imshow(
                np.ma.masked_invalid(matrix),
                vmin=vmin,
                vmax=vmax,
                cmap=cmap,
            )
            row_images[metric] = image
            for source_index in range(3):
                for target_index in range(3):
                    value = matrix[source_index, target_index]
                    text = "—" if np.isnan(value) else f"{value:.3f}"
                    color = (
                        "#555555"
                        if np.isnan(value)
                        else ("white" if value < (vmin + vmax) / 2 else "black")
                    )
                    axis.text(
                        target_index,
                        source_index,
                        text,
                        ha="center",
                        va="center",
                        color=color,
                        fontsize=9.5,
                    )
            axis.set_xticks(range(3), [DATASET_NAMES[name] for name in DATASET_ORDER], rotation=28, ha="right")
            axis.tick_params(axis="x", labelbottom=True)
            axis.set_yticks(range(3), [DATASET_NAMES[name] for name in DATASET_ORDER])
            if row_index == 0:
                axis.set_title(MODEL_NAMES[model])
            if column_index == 0:
                axis.set_ylabel(f"{METRIC_NAMES[metric]}\nSource dataset")
            axis.set_xlabel("Target dataset")
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_color("#888888")
                spine.set_linewidth(0.6)
    figure.suptitle("External zero-shot cross-dataset performance")
    for row_index, metric in enumerate(("macro_f1", "macro_auroc")):
        colorbar = figure.colorbar(
            row_images[metric],
            ax=axes[row_index, :].tolist(),
            fraction=0.025,
            pad=0.025,
            aspect=24,
        )
        colorbar.set_label(METRIC_NAMES[metric])
    figure.subplots_adjust(
        top=0.90,
        bottom=0.11,
        left=0.13,
        right=0.90,
        hspace=0.48,
        wspace=0.12,
    )
    return save_figure(figure, "02_zero_shot_heatmaps")


def plot_adaptation(
    metric: str,
    stem: str,
    title: str,
    output_dir: Path = FIGURES_DIR,
    annotate_values: bool = False,
) -> list[Path]:
    data = load_table("adaptation_results.csv")
    figure, axes = plt.subplots(2, 3, figsize=(15, 8.2), sharex=True, sharey=True)
    annotations_by_axis = {axis: [] for axis in axes.flat}
    x_values = (0, 10, 100)
    x_labels = ("Zero-shot\n(0%)", "10% target-data\nfine-tuning", "100% target-data\nfine-tuning")
    for axis, (source, target) in zip(axes.flat, external_directions(), strict=True):
        subset = data[
            (data["source_dataset"] == source) & (data["target_dataset"] == target)
        ]
        values_by_model = {}
        for candidate_model in BASE_MODEL_ORDER:
            candidate_data = subset[subset['model'] == candidate_model].set_index(
                'fine_tuning_fraction'
            )
            values_by_model[candidate_model] = [
                float(candidate_data.loc[fraction, metric]) for fraction in x_values
            ]
        for model_index, model in enumerate(BASE_MODEL_ORDER):
            model_data = subset[subset["model"] == model].set_index("fine_tuning_fraction")
            values = values_by_model[model]
            axis.plot(
                range(3),
                values,
                marker="o",
                markersize=5,
                linewidth=2,
                color=MODEL_COLORS[model],
                label=MODEL_NAMES[model],
            )
            if annotate_values:
                base_offsets = ((-14, 10), (12, 13), (14, -13))
                for stage_index, value in enumerate(values):
                    nearest_value = min(
                        abs(value - values_by_model[other_model][stage_index])
                        for other_model in BASE_MODEL_ORDER
                        if other_model != model
                    )
                    proximity = max(0.0, min(1.0, (0.025 - nearest_value) / 0.025))
                    separation = int(round(8 * proximity))
                    x_offset, y_offset = base_offsets[model_index]
                    x_offset += -separation if model_index == 0 else separation
                    y_offset += separation if model_index < 2 else -separation
                    annotation = axis.annotate(
                        f'{value:.3f}',
                        xy=(stage_index, value),
                        xytext=(x_offset, y_offset),
                        textcoords='offset points',
                        ha='center',
                        va='bottom' if y_offset > 0 else 'top',
                        fontsize=6.8,
                        color=MODEL_COLORS[model],
                        arrowprops={
                            'arrowstyle': '-',
                            'color': MODEL_COLORS[model],
                            'linewidth': 0.45,
                            'shrinkA': 1.5,
                            'shrinkB': 2.5,
                        },
                        clip_on=False,
                    )
                    annotations_by_axis[axis].append((model_index, annotation))
        axis.set_title(direction_name(source, target), fontsize=11)
        axis.set_xticks(range(3), x_labels)
        metric_axis(axis, metric)
    figure.suptitle(title)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3, frameon=False)
    figure.subplots_adjust(top=0.86, bottom=0.12, left=0.07, right=0.99, hspace=0.34, wspace=0.14)
    if annotate_values:
        model_steps = ((-2, 2), (2, 2), (3, -3))
        for _ in range(16):
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            moved_annotation = False
            for axis, annotations in annotations_by_axis.items():
                boxes = [
                    Text.get_window_extent(annotation, renderer)
                    for _, annotation in annotations
                ]
                for left_index in range(len(annotations)):
                    for right_index in range(left_index + 1, len(annotations)):
                        if not boxes[left_index].overlaps(boxes[right_index]):
                            continue
                        for annotation_index in (left_index, right_index):
                            model_index, annotation = annotations[annotation_index]
                            x_step, y_step = model_steps[model_index]
                            x_offset, y_offset = annotation.xyann
                            annotation.xyann = (
                                x_offset + x_step,
                                y_offset + y_step,
                            )
                        moved_annotation = True
                axis_box = axis.get_window_extent(renderer)
                padding_pixels = 2.0
                points_per_pixel = 72.0 / figure.dpi
                for (_, annotation), box in zip(annotations, boxes, strict=True):
                    x_adjustment = 0.0
                    y_adjustment = 0.0
                    if box.x0 < axis_box.x0 + padding_pixels:
                        x_adjustment = axis_box.x0 + padding_pixels - box.x0
                    elif box.x1 > axis_box.x1 - padding_pixels:
                        x_adjustment = axis_box.x1 - padding_pixels - box.x1
                    if box.y0 < axis_box.y0 + padding_pixels:
                        y_adjustment = axis_box.y0 + padding_pixels - box.y0
                    elif box.y1 > axis_box.y1 - padding_pixels:
                        y_adjustment = axis_box.y1 - padding_pixels - box.y1
                    if x_adjustment or y_adjustment:
                        x_offset, y_offset = annotation.xyann
                        annotation.xyann = (
                            x_offset + x_adjustment * points_per_pixel,
                            y_offset + y_adjustment * points_per_pixel,
                        )
                        moved_annotation = True
            if not moved_annotation:
                break
    return save_figure(figure, stem, output_dir)


def plot_hybrids() -> list[Path]:
    data = load_table("hybrid_results.csv")
    positions = np.arange(len(DATASET_ORDER), dtype=float)
    width = 0.20
    offsets = (
        np.arange(len(HYBRID_MODEL_ORDER)) - ((len(HYBRID_MODEL_ORDER) - 1) / 2)
    ) * width
    outputs = []
    metric_figures = (
        (
            "macro_f1",
            "04a_hybrid_ordering_macro_f1",
            "Hybrid component-order comparison: Macro-F1",
        ),
        (
            "macro_auprc",
            "04b_hybrid_ordering_macro_auprc",
            "Hybrid component-order comparison: Macro-AUPRC",
        ),
    )
    for metric, stem, title in metric_figures:
        figure, axis = plt.subplots(figsize=(12.5, 6.8))
        for offset, model in zip(offsets, HYBRID_MODEL_ORDER, strict=True):
            subset = data[data["model"] == model].set_index("dataset")
            values = [
                float(subset.loc[dataset, metric]) for dataset in DATASET_ORDER
            ]
            bars = axis.bar(
                positions + offset,
                values,
                width=width * 0.88,
                color=MODEL_COLORS[model],
                label=MODEL_NAMES[model],
                edgecolor="white",
                linewidth=0.5,
            )
            for bar, value in zip(bars, values, strict=True):
                axis.annotate(
                    f"{value:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=9.5,
                    color="#222222",
                    clip_on=False,
                )
        axis.set_xticks(
            positions,
            [DATASET_NAMES[name] for name in DATASET_ORDER],
            fontsize=12,
        )
        axis.set_xlabel("Dataset", fontsize=12, labelpad=9)
        metric_axis(axis, metric)
        axis.set_ylabel(METRIC_NAMES[metric], fontsize=12)
        axis.tick_params(axis="y", labelsize=11)
        figure.suptitle(title, fontsize=16, y=0.97)
        handles, labels = axis.get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.91),
            ncol=4,
            frameon=False,
            fontsize=10.5,
        )
        figure.subplots_adjust(
            top=0.80,
            bottom=0.14,
            left=0.08,
            right=0.99,
        )
        outputs.extend(save_figure(figure, stem))
    return outputs


def plot_tirex_comparison() -> list[Path]:
    conventional = load_table("zero_shot_results.csv")
    tirex = load_table("tirex_zero_shot_results.csv")
    data = pd.concat([conventional, tirex], ignore_index=True)
    directions = external_directions()
    direction_keys = tuple(f"{source}_to_{target}" for source, target in directions)
    data["direction_key"] = data["source_dataset"] + "_to_" + data["target_dataset"]
    positions = np.arange(len(direction_keys), dtype=float)
    width = 0.20
    offsets = (
        np.arange(len(ZERO_SHOT_MODEL_ORDER))
        - ((len(ZERO_SHOT_MODEL_ORDER) - 1) / 2)
    ) * width
    indexed = data.set_index(["model", "direction_key"])
    outputs = []
    metric_figures = (
        (
            "macro_f1",
            "05a_tirex_zero_shot_macro_f1",
            "Frozen TiRex versus conventional zero-shot transfer: Macro-F1",
        ),
        (
            "macro_auroc",
            "05b_tirex_zero_shot_macro_auroc",
            "Frozen TiRex versus conventional zero-shot transfer: Macro-AUROC",
        ),
    )
    for metric, stem, title in metric_figures:
        figure, axis = plt.subplots(figsize=(15.5, 7.5))
        for offset, model in zip(offsets, ZERO_SHOT_MODEL_ORDER, strict=True):
            values = [
                float(indexed.loc[(model, direction_key), metric])
                for direction_key in direction_keys
            ]
            bars = axis.bar(
                positions + offset,
                values,
                width=width * 0.86,
                color=MODEL_COLORS[model],
                label=MODEL_NAMES[model],
                edgecolor="white",
                linewidth=0.5,
            )
            for bar, value in zip(bars, values, strict=True):
                axis.annotate(
                    f"{value:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color="#222222",
                    clip_on=False,
                )
        axis.set_xticks(
            positions,
            [
                f"{DATASET_NAMES[source]}\n→ {DATASET_NAMES[target]}"
                for source, target in directions
            ],
            rotation=25,
            ha="right",
            fontsize=10.5,
        )
        axis.set_xlabel("Transfer direction", fontsize=12, labelpad=12)
        metric_axis(axis, metric)
        axis.set_ylabel(METRIC_NAMES[metric], fontsize=12)
        axis.tick_params(axis="y", labelsize=11)
        figure.suptitle(title, fontsize=16, y=0.97)
        handles, labels = axis.get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.91),
            ncol=4,
            frameon=False,
            fontsize=11,
        )
        figure.text(
            0.5,
            0.018,
            "TiRex uses a frozen pretrained backbone with a source-trained linear probe; "
            "no target fine-tuning is performed, and methods are not parameter-matched.",
            ha="center",
            fontsize=10,
            color="#444444",
        )
        figure.subplots_adjust(
            top=0.80,
            bottom=0.30,
            left=0.07,
            right=0.99,
        )
        outputs.extend(save_figure(figure, stem))
    return outputs


def plot_balanced() -> list[Path]:
    data = load_table("balanced_class_comparison.csv").set_index("comparison_method")
    metrics = ("macro_f1", "micro_f1", "macro_auroc", "macro_auprc")
    positions = np.arange(len(metrics))
    width = 0.34
    figure, axis = plt.subplots(figsize=(9.5, 5.5))
    for offset, method, label in (
        (-width / 2, "standard_gru", "Standard GRU"),
        (width / 2, "balanced_gru", "Balanced-class GRU"),
    ):
        values = [float(data.loc[method, metric]) for metric in metrics]
        bars = axis.bar(
            positions + offset,
            values,
            width=width,
            label=label,
            color=MODEL_COLORS[method],
            edgecolor="white",
        )
        axis.bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=3, fontsize=9)
    axis.set_xticks(positions, [METRIC_NAMES[metric] for metric in metrics])
    axis.set_title("PTB-XL GRU: standard versus balanced-class sampling")
    axis.set_ylabel("Metric value")
    axis.set_ylim(0, 1)
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, loc="upper left")
    figure.tight_layout()
    return save_figure(figure, "06_balanced_class_comparison")


def validate_phase3_resnet1d_extension_data(
    zero_shot: pd.DataFrame,
    adaptation: pd.DataFrame,
) -> None:
    expected_models = set(BASE_MODEL_ORDER)
    expected_directions = set(external_directions())
    zero_directions = set(zip(zero_shot["source_dataset"], zero_shot["target_dataset"]))
    adaptation_directions = set(
        zip(adaptation["source_dataset"], adaptation["target_dataset"])
    )
    if len(zero_shot) != 18 or set(zero_shot["model"]) != expected_models:
        raise ValueError("Expected 18 zero-shot rows: six directions for each base model")
    if zero_directions != expected_directions:
        raise ValueError("Zero-shot table does not contain exactly the six external directions")
    if (zero_shot["source_dataset"] == zero_shot["target_dataset"]).any():
        raise ValueError("Zero-shot table contains an excluded source-target diagonal")
    if len(adaptation) != 54 or set(adaptation["model"]) != expected_models:
        raise ValueError("Expected 54 adaptation rows: six directions, three models, three stages")
    if adaptation_directions != expected_directions:
        raise ValueError("Adaptation table does not contain exactly the six external directions")
    for _, group in adaptation.groupby(["model", "source_dataset", "target_dataset"]):
        if set(group["fine_tuning_fraction"].astype(int)) != {0, 10, 100}:
            raise ValueError("Every adaptation series must contain 0%, 10%, and 100%")
    metric_columns = ["macro_f1", "macro_auroc"]
    if not np.isfinite(zero_shot[metric_columns].to_numpy(dtype=float)).all():
        raise ValueError("Zero-shot table contains non-finite plotted metrics")
    if not np.isfinite(adaptation[metric_columns].to_numpy(dtype=float)).all():
        raise ValueError("Adaptation table contains non-finite plotted metrics")


def plot_phase3_resnet1d_zero_shot(
    data: pd.DataFrame,
    output_dir: Path,
) -> list[Path]:
    directions = external_directions()
    positions = np.arange(len(directions), dtype=float)
    width = 0.25
    offsets = (-width, 0.0, width)
    direction_labels = [f"D{index}" for index in range(1, len(directions) + 1)]
    indexed = data.set_index(["model", "source_dataset", "target_dataset"])
    outputs = []
    metric_figures = (
        (
            "macro_f1",
            "phase3_resnet1d_zero_shot_macro_f1",
            "Phase 3 cross-dataset zero-shot comparison: Macro-F1",
        ),
        (
            "macro_auroc",
            "phase3_resnet1d_zero_shot_macro_auroc",
            "Phase 3 cross-dataset zero-shot comparison: Macro-AUROC",
        ),
    )
    for metric, stem, title in metric_figures:
        figure, axis = plt.subplots(figsize=(13.5, 7.1))
        for offset, model in zip(offsets, BASE_MODEL_ORDER, strict=True):
            values = [
                float(indexed.loc[(model, source, target), metric])
                for source, target in directions
            ]
            bars = axis.bar(
                positions + offset,
                values,
                width=width * 0.72,
                color=MODEL_COLORS[model],
                label=MODEL_NAMES[model],
                edgecolor="white",
                linewidth=0.5,
            )
            for bar, value in zip(bars, values, strict=True):
                axis.annotate(
                    f"{value:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color="#222222",
                    clip_on=False,
                )
        axis.set_xticks(positions, direction_labels, fontsize=11)
        axis.set_xlabel("Cross-dataset direction", fontsize=12, labelpad=9)
        metric_axis(axis, metric)
        axis.set_ylabel(METRIC_NAMES[metric], fontsize=12)
        axis.tick_params(axis="y", labelsize=11)
        figure.suptitle(title, fontsize=16, y=0.97)
        handles, labels = axis.get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.91),
            ncol=3,
            frameon=False,
            fontsize=11,
        )
        for index, (source, target) in enumerate(directions):
            row = index // 3
            column = index % 3
            figure.text(
                (0.18, 0.50, 0.82)[column],
                (0.095, 0.038)[row],
                f"D{index + 1}: {direction_name(source, target)}",
                ha="center",
                fontsize=10,
                color="#333333",
            )
        figure.subplots_adjust(
            top=0.80,
            bottom=0.22,
            left=0.08,
            right=0.99,
        )
        outputs.extend(save_figure(figure, stem, output_dir))
    return outputs


def generate_phase3_resnet1d_extension_figures() -> list[Path]:
    zero_shot = load_table("zero_shot_results.csv")
    adaptation = load_table("adaptation_results.csv")
    validate_phase3_resnet1d_extension_data(zero_shot, adaptation)
    output_dir = FIGURES_DIR / "phase3_resnet1d_extension"
    outputs = plot_phase3_resnet1d_zero_shot(zero_shot, output_dir)
    outputs.extend(
        plot_adaptation(
            "macro_f1",
            "phase3_resnet1d_adaptation_macro_f1",
            "Phase 3 cross-dataset adaptation: zero-shot to target-data fine-tuning (Macro-F1)",
            output_dir,
            annotate_values=True,
        )
    )
    for path in outputs:
        print(f"wrote {path.relative_to(PROJECT_ROOT)}")
    return outputs


def generate_figures() -> list[Path]:
    ensure_output_directories()
    outputs = []
    outputs.extend(plot_in_domain())
    outputs.extend(plot_zero_shot_heatmaps())
    outputs.extend(
        plot_adaptation(
            "macro_f1",
            "03_adaptation_macro_f1",
            "Cross-dataset adaptation: zero-shot to target-data fine-tuning (Macro-F1)",
        )
    )
    outputs.extend(
        plot_adaptation(
            "macro_auprc",
            "03s_adaptation_macro_auprc_supplementary",
            "Cross-dataset adaptation: zero-shot to target-data fine-tuning (Macro-AUPRC)",
        )
    )
    outputs.extend(plot_hybrids())
    outputs.extend(plot_tirex_comparison())
    outputs.extend(plot_balanced())
    for path in outputs:
        print(f"wrote {path.relative_to(PROJECT_ROOT)}")
    return outputs


def main() -> None:
    generate_figures()


if __name__ == "__main__":
    main()
