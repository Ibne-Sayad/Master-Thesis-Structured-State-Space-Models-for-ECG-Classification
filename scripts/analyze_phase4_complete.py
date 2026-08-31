"""Audit and analyze all completed Phase 4 fine-tuning experiments.

The raw experiment tree is treated as read-only. All derived artifacts are
written to ``results/phase4_complete_analysis``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "runs" / "phase4"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "phase4_complete_analysis"
MODELS = ("gru", "mamba")
DIRECTIONS = (
    ("ptbxl", "cpsc2018"),
    ("ptbxl", "chapman_shaoxing"),
    ("cpsc2018", "ptbxl"),
    ("cpsc2018", "chapman_shaoxing"),
    ("chapman_shaoxing", "ptbxl"),
    ("chapman_shaoxing", "cpsc2018"),
)
FULL_CURVE_DIRECTION = ("ptbxl", "cpsc2018")
FULL_CURVE_FRACTIONS = (1, 5, 10, 25, 100)
COMMON_FRACTIONS = (10, 100)
EXPECTED_SEED = 42
METRIC_FIELDS = (
    "test_loss",
    "test_macro_f1",
    "test_micro_f1",
    "test_macro_auroc",
    "test_macro_auprc",
)
COMPARISON_METRICS = ("test_macro_f1", "test_macro_auroc", "test_macro_auprc")
CSV_FIELDS = (
    "source_dataset",
    "target_dataset",
    "direction",
    "model",
    "fine_tuning_fraction_percent",
    "seed",
    "selected_train_samples",
    "available_target_train_samples",
    "best_epoch",
    *METRIC_FIELDS,
    "result_directory",
    "test_metrics_path",
)
DISPLAY_DATASET = {
    "ptbxl": "PTB-XL",
    "cpsc2018": "CPSC2018",
    "chapman_shaoxing": "Chapman-Shaoxing",
}
COLORS = {"gru": "#4472C4", "mamba": "#D55E00"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def expected_keys() -> set[tuple[str, str, str, int, int]]:
    keys: set[tuple[str, str, str, int, int]] = set()
    for source, target in DIRECTIONS:
        fractions = FULL_CURVE_FRACTIONS if (source, target) == FULL_CURVE_DIRECTION else COMMON_FRACTIONS
        for model in MODELS:
            for fraction in fractions:
                keys.add((source, target, model, fraction, EXPECTED_SEED))
    return keys


def key_dict(key: tuple[str, str, str, int, int]) -> dict[str, Any]:
    source, target, model, fraction, seed = key
    return {
        "source_dataset": source,
        "target_dataset": target,
        "model": model,
        "fine_tuning_fraction_percent": fraction,
        "seed": seed,
    }


def finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_yaml(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError("checkpoint payload is not a mapping")
    return payload


def relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def path_identity(metrics_path: Path, run_root: Path) -> tuple[str, str, str, int, int] | None:
    try:
        parts = metrics_path.relative_to(run_root).parts
        transfer, model, fraction_part, seed_part, filename = parts
        source, target = transfer.split("_to_", maxsplit=1)
        if filename != "test_metrics.json":
            return None
        return source, target, model, int(fraction_part.removeprefix("frac_")), int(seed_part.removeprefix("seed_"))
    except (ValueError, TypeError):
        return None


def metric_identity(metrics: dict[str, Any]) -> tuple[str, str, str, int, int] | None:
    try:
        fraction = float(metrics["target_fraction"])
        if not fraction.is_integer():
            return None
        return (
            str(metrics["source_dataset"]),
            str(metrics["target_dataset"]),
            str(metrics["model"]).lower(),
            int(fraction),
            int(metrics["random_seed"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def add_issue(issues: list[dict[str, Any]], category: str, path: Path | str, detail: str) -> None:
    issues.append({"category": category, "path": relative_path(path) if isinstance(path, Path) else path, "detail": detail})


def audit_run(metrics_path: Path, run_root: Path, issues: list[dict[str, Any]]) -> dict[str, Any] | None:
    run_dir = metrics_path.parent
    try:
        metrics = load_json(metrics_path)
    except Exception as error:  # audit must record corrupt evidence rather than hide it
        add_issue(issues, "invalid_json", metrics_path, repr(error))
        return None
    if not isinstance(metrics, dict):
        add_issue(issues, "invalid_json_shape", metrics_path, "top-level value is not an object")
        return None

    path_key = path_identity(metrics_path, run_root)
    json_key = metric_identity(metrics)
    if path_key is None:
        add_issue(issues, "unrecognized_result_path", metrics_path, "path does not match transfer/model/fraction/seed/test_metrics.json")
    if json_key is None:
        add_issue(issues, "invalid_experiment_identity", metrics_path, "missing or invalid identity fields in test_metrics.json")
        return None
    if path_key is not None and path_key != json_key:
        add_issue(issues, "path_metric_identity_mismatch", metrics_path, f"path={path_key!r}; JSON={json_key!r}")

    source, target, model, fraction, seed = json_key
    for filename in ("test_metrics.json", "best.pt", "last.pt"):
        required = run_dir / filename
        if not required.is_file():
            add_issue(issues, "missing_required_artifact", required, f"missing {filename}")
        elif required.stat().st_size == 0:
            add_issue(issues, "empty_required_artifact", required, f"{filename} is zero bytes")

    if metrics.get("mode") != "finetune":
        add_issue(issues, "unexpected_mode", metrics_path, f"mode={metrics.get('mode')!r}")
    for field in METRIC_FIELDS:
        value = metrics.get(field)
        if not finite_number(value):
            add_issue(issues, "missing_null_or_nonfinite_metric", metrics_path, f"{field}={value!r}")
        elif field != "test_loss" and not 0.0 <= float(value) <= 1.0:
            add_issue(issues, "metric_out_of_range", metrics_path, f"{field}={value!r}")
        elif field == "test_loss" and float(value) < 0.0:
            add_issue(issues, "metric_out_of_range", metrics_path, f"{field}={value!r}")

    best_epoch = metrics.get("best_epoch")
    if not isinstance(best_epoch, int) or isinstance(best_epoch, bool) or best_epoch < 1:
        add_issue(issues, "invalid_best_epoch", metrics_path, f"best_epoch={best_epoch!r}")

    selected = metrics.get("selected_train_samples")
    available = metrics.get("available_target_train_samples")
    if not isinstance(selected, int) or not isinstance(available, int) or selected < 1 or available < selected:
        add_issue(issues, "invalid_sample_counts", metrics_path, f"selected={selected!r}; available={available!r}")
    elif selected != math.ceil(available * fraction / 100.0):
        add_issue(issues, "fraction_sample_count_mismatch", metrics_path, f"selected={selected}; expected ceil({available}*{fraction}/100)={math.ceil(available*fraction/100.0)}")

    history_path = run_dir / "history.json"
    history: list[dict[str, Any]] | None = None
    if not history_path.is_file():
        add_issue(issues, "missing_supporting_artifact", history_path, "history.json is missing")
    else:
        try:
            history_data = load_json(history_path)
            if not isinstance(history_data, list) or not history_data:
                raise ValueError("history is not a non-empty list")
            history = history_data
            epochs = [row.get("epoch") for row in history]
            if epochs != list(range(1, len(history) + 1)):
                add_issue(issues, "history_epoch_sequence", history_path, f"epochs={epochs!r}")
            valid_rows = [row for row in history if finite_number(row.get("val_macro_auroc"))]
            if len(valid_rows) != len(history):
                add_issue(issues, "history_nonfinite_selection_metric", history_path, "one or more val_macro_auroc values are invalid")
            elif valid_rows:
                history_best_epoch = max(valid_rows, key=lambda row: row["val_macro_auroc"])["epoch"]
                if history_best_epoch != best_epoch:
                    add_issue(issues, "best_epoch_history_mismatch", metrics_path, f"metrics best_epoch={best_epoch}; maximum validation Macro AUROC epoch={history_best_epoch}")
        except Exception as error:
            add_issue(issues, "invalid_history", history_path, repr(error))

    selected_path = run_dir / "selected_target_train_samples.csv"
    if selected_path.is_file() and isinstance(selected, int):
        try:
            with selected_path.open("r", encoding="utf-8-sig", newline="") as handle:
                selected_rows = list(csv.DictReader(handle))
            if len(selected_rows) != selected:
                add_issue(issues, "selected_sample_file_count_mismatch", selected_path, f"CSV rows={len(selected_rows)}; metrics selected={selected}")
        except Exception as error:
            add_issue(issues, "invalid_selected_sample_file", selected_path, repr(error))
    else:
        add_issue(issues, "missing_supporting_artifact", selected_path, "selected_target_train_samples.csv is missing")

    config_path = run_dir / "config_used.yaml"
    if config_path.is_file():
        try:
            config = load_yaml(config_path)
            phase4 = config["phase4"]
            config_identity = (
                str(phase4["source_dataset"]), str(phase4["target_dataset"]), str(phase4["model"]).lower(),
                int(float(phase4["target_fraction"])), int(phase4["random_seed"]),
            )
            if config_identity != json_key:
                add_issue(issues, "config_metric_identity_mismatch", config_path, f"config={config_identity!r}; JSON={json_key!r}")
            configured_epochs = int(config["training"]["epochs"])
            if history is not None and len(history) != configured_epochs:
                add_issue(issues, "incomplete_training_history", history_path, f"history rows={len(history)}; configured epochs={configured_epochs}")
        except Exception as error:
            add_issue(issues, "invalid_config", config_path, repr(error))
    else:
        add_issue(issues, "missing_supporting_artifact", config_path, "config_used.yaml is missing")

    submission_config_path = run_dir / "submission_config.yaml"
    if submission_config_path.is_file():
        try:
            submission_config = load_yaml(submission_config_path)
            submission_phase4 = submission_config["phase4"]
            submission_identity = (
                str(submission_phase4["source_dataset"]), str(submission_phase4["target_dataset"]),
                str(submission_phase4["model"]).lower(), int(float(submission_phase4["target_fraction"])),
                int(submission_phase4["random_seed"]),
            )
            if submission_identity != json_key:
                add_issue(issues, "submission_config_identity_mismatch", submission_config_path, f"submission={submission_identity!r}; JSON={json_key!r}")
        except Exception as error:
            add_issue(issues, "invalid_submission_config", submission_config_path, repr(error))
    else:
        add_issue(issues, "missing_optional_submission_artifact", submission_config_path, "submission_config.yaml is absent; core result evidence is present")

    submission_metadata_path = run_dir / "submission_metadata.json"
    if submission_metadata_path.is_file():
        try:
            metadata = load_json(submission_metadata_path)
            metadata_identity = (
                str(metadata["source_dataset"]), str(metadata["target_dataset"]), str(metadata["model"]).lower(),
                int(float(metadata["target_fraction"])), int(metadata["random_seed"]),
            )
            if metadata_identity != json_key:
                add_issue(issues, "submission_metadata_identity_mismatch", submission_metadata_path, f"metadata={metadata_identity!r}; JSON={json_key!r}")
            if metadata.get("status") != "completed":
                add_issue(issues, "submission_metadata_status", submission_metadata_path, f"status={metadata.get('status')!r}")
            if metadata.get("best_epoch") != best_epoch:
                add_issue(issues, "submission_metadata_best_epoch_mismatch", submission_metadata_path, f"metadata={metadata.get('best_epoch')!r}; JSON={best_epoch!r}")
            for field in METRIC_FIELDS:
                metadata_value = metadata.get("test_metrics", {}).get(field)
                metric_value = metrics.get(field)
                if finite_number(metadata_value) and finite_number(metric_value) and not math.isclose(float(metadata_value), float(metric_value), rel_tol=0.0, abs_tol=1e-15):
                    add_issue(issues, "submission_metadata_metric_mismatch", submission_metadata_path, f"{field}: metadata={metadata_value!r}; JSON={metric_value!r}")
        except Exception as error:
            add_issue(issues, "invalid_submission_metadata", submission_metadata_path, repr(error))
    else:
        add_issue(issues, "missing_optional_submission_artifact", submission_metadata_path, "submission_metadata.json is absent; core result evidence is present")

    for checkpoint_name in ("best.pt", "last.pt"):
        checkpoint_path = run_dir / checkpoint_name
        if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
            continue
        try:
            checkpoint = load_checkpoint(checkpoint_path)
            checkpoint_model = checkpoint.get("model_name")
            if checkpoint_model is not None and str(checkpoint_model).lower() != model:
                add_issue(issues, "checkpoint_model_mismatch", checkpoint_path, f"checkpoint model={checkpoint_model!r}; JSON model={model!r}")
            checkpoint_epoch = checkpoint.get("epoch")
            if checkpoint_name == "best.pt" and checkpoint_epoch != best_epoch:
                add_issue(issues, "best_checkpoint_epoch_mismatch", checkpoint_path, f"checkpoint epoch={checkpoint_epoch!r}; metrics best_epoch={best_epoch!r}")
            if checkpoint_name == "last.pt" and history is not None and checkpoint_epoch != len(history):
                add_issue(issues, "last_checkpoint_epoch_mismatch", checkpoint_path, f"checkpoint epoch={checkpoint_epoch!r}; history rows={len(history)}")
        except Exception as error:
            add_issue(issues, "unreadable_checkpoint", checkpoint_path, repr(error))

    return {
        "source_dataset": source,
        "target_dataset": target,
        "direction": f"{source}_to_{target}",
        "model": model,
        "fine_tuning_fraction_percent": fraction,
        "seed": seed,
        "selected_train_samples": selected,
        "available_target_train_samples": available,
        "best_epoch": best_epoch,
        **{field: metrics.get(field) for field in METRIC_FIELDS},
        "result_directory": relative_path(run_dir),
        "test_metrics_path": relative_path(metrics_path),
    }


def audit_all(run_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    metrics_paths = sorted(run_root.glob("**/test_metrics.json"))
    rows = [row for path in metrics_paths if (row := audit_run(path, run_root, issues)) is not None]
    actual_keys = [
        (row["source_dataset"], row["target_dataset"], row["model"], row["fine_tuning_fraction_percent"], row["seed"])
        for row in rows
    ]
    expected = expected_keys()
    key_counts = Counter(actual_keys)
    duplicates = [key_dict(key) | {"count": count} for key, count in sorted(key_counts.items()) if count > 1]
    missing = [key_dict(key) for key in sorted(expected - set(actual_keys))]
    unexpected = [key_dict(key) for key in sorted(set(actual_keys) - expected)]
    for item in duplicates:
        add_issue(issues, "duplicate_experiment", "runs/phase4", json.dumps(item, sort_keys=True))
    for item in missing:
        add_issue(issues, "missing_expected_experiment", "runs/phase4", json.dumps(item, sort_keys=True))
    for item in unexpected:
        add_issue(issues, "unexpected_experiment", "runs/phase4", json.dumps(item, sort_keys=True))

    expected_result_dirs = {
        run_root / f"{source}_to_{target}" / model / f"frac_{fraction}" / f"seed_{seed}"
        for source, target, model, fraction, seed in expected
    }
    artifact_counts = {
        name: sum((directory / name).is_file() for directory in expected_result_dirs)
        for name in ("test_metrics.json", "best.pt", "last.pt")
    }
    issue_counts = dict(sorted(Counter(issue["category"] for issue in issues).items()))
    audit = {
        "status": "PASS" if not issues else "PASS_WITH_ANOMALIES" if not missing and not duplicates and not unexpected and artifact_counts == {"test_metrics.json": 30, "best.pt": 30, "last.pt": 30} else "FAIL",
        "expected_experiment_count": len(expected),
        "discovered_test_metrics_count": len(metrics_paths),
        "unique_experiment_count": len(set(actual_keys)),
        "required_artifact_counts_across_expected_experiments": artifact_counts,
        "missing_expected_experiments": missing,
        "duplicate_experiments": duplicates,
        "unexpected_experiments": unexpected,
        "issue_counts": issue_counts,
        "issues": issues,
    }
    rows.sort(key=lambda row: (
        DIRECTIONS.index((row["source_dataset"], row["target_dataset"])),
        MODELS.index(row["model"]), row["fine_tuning_fraction_percent"], row["seed"],
    ))
    return rows, audit


def index_rows(rows: Iterable[dict[str, Any]]) -> dict[tuple[str, str, str, int], dict[str, Any]]:
    return {
        (row["source_dataset"], row["target_dataset"], row["model"], row["fine_tuning_fraction_percent"]): row
        for row in rows
    }


def compare_models(rows: list[dict[str, Any]], fraction: int) -> list[dict[str, Any]]:
    indexed = index_rows(rows)
    comparisons: list[dict[str, Any]] = []
    for source, target in DIRECTIONS:
        gru = indexed[(source, target, "gru", fraction)]
        mamba = indexed[(source, target, "mamba", fraction)]
        record: dict[str, Any] = {
            "source_dataset": source,
            "target_dataset": target,
            "direction": f"{source}_to_{target}",
            "fine_tuning_fraction_percent": fraction,
        }
        for metric in COMPARISON_METRICS:
            short = metric.removeprefix("test_")
            record[f"gru_{short}"] = gru[metric]
            record[f"mamba_{short}"] = mamba[metric]
            record[f"mamba_minus_gru_{short}"] = mamba[metric] - gru[metric]
        f1_delta = record["mamba_minus_gru_macro_f1"]
        record["macro_f1_winner"] = "mamba" if f1_delta > 0 else "gru" if f1_delta < 0 else "tie"
        comparisons.append(record)
    return comparisons


def fraction_changes(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    indexed = index_rows(rows)
    changes: list[dict[str, Any]] = []
    for source, target in DIRECTIONS:
        for model in MODELS:
            low = indexed[(source, target, model, 10)]
            high = indexed[(source, target, model, 100)]
            record: dict[str, Any] = {
                "source_dataset": source,
                "target_dataset": target,
                "direction": f"{source}_to_{target}",
                "model": model,
                "from_fraction_percent": 10,
                "to_fraction_percent": 100,
            }
            for metric in COMPARISON_METRICS:
                short = metric.removeprefix("test_")
                record[f"{short}_at_10"] = low[metric]
                record[f"{short}_at_100"] = high[metric]
                record[f"{short}_change"] = high[metric] - low[metric]
            changes.append(record)
    return changes


def adaptation_curves(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    indexed = index_rows(rows)
    curves: list[dict[str, Any]] = []
    for model in MODELS:
        points = [indexed[(*FULL_CURVE_DIRECTION, model, fraction)] for fraction in FULL_CURVE_FRACTIONS]
        steps = []
        for prior, current in zip(points, points[1:]):
            step: dict[str, Any] = {
                "from_fraction_percent": prior["fine_tuning_fraction_percent"],
                "to_fraction_percent": current["fine_tuning_fraction_percent"],
            }
            for metric in COMPARISON_METRICS:
                short = metric.removeprefix("test_")
                step[f"{short}_change"] = current[metric] - prior[metric]
            steps.append(step)
        monotonic = {
            metric.removeprefix("test_"): all(b[metric] >= a[metric] for a, b in zip(points, points[1:]))
            for metric in COMPARISON_METRICS
        }
        regressions = [
            {"metric": metric.removeprefix("test_"), **step}
            for step in steps for metric in COMPARISON_METRICS
            if step[f"{metric.removeprefix('test_')}_change"] < 0
        ]
        curves.append({
            "model": model,
            "source_dataset": FULL_CURVE_DIRECTION[0],
            "target_dataset": FULL_CURVE_DIRECTION[1],
            "points": [
                {
                    "fine_tuning_fraction_percent": point["fine_tuning_fraction_percent"],
                    **{metric.removeprefix("test_"): point[metric] for metric in COMPARISON_METRICS},
                }
                for point in points
            ],
            "adjacent_changes": steps,
            "monotonic_non_decreasing": monotonic,
            "regressions": regressions,
        })
    return curves


def mean_macro_f1(rows: list[dict[str, Any]], model: str, fraction: int) -> float:
    values = [row["test_macro_f1"] for row in rows if row["model"] == model and row["fine_tuning_fraction_percent"] == fraction]
    if len(values) != len(DIRECTIONS):
        raise ValueError(f"expected {len(DIRECTIONS)} values for {model} at {fraction}%, found {len(values)}")
    return sum(values) / len(values)


def build_summary(rows: list[dict[str, Any]], audit: dict[str, Any]) -> dict[str, Any]:
    comparisons_10 = compare_models(rows, 10)
    comparisons_100 = compare_models(rows, 100)
    changes = fraction_changes(rows)
    curves = adaptation_curves(rows)
    return {
        "scope": {
            "phase": 4,
            "seed": EXPECTED_SEED,
            "models": list(MODELS),
            "directions": [f"{source}_to_{target}" for source, target in DIRECTIONS],
            "experiment_count": len(rows),
            "note": "Single-seed descriptive analysis; no inferential statistics or significance claims.",
        },
        "audit": audit,
        "mean_macro_f1_across_six_directions": {
            str(fraction): {model: mean_macro_f1(rows, model, fraction) for model in MODELS}
            for fraction in COMMON_FRACTIONS
        },
        "model_comparisons": {"10_percent": comparisons_10, "100_percent": comparisons_100},
        "fraction_changes_10_to_100": changes,
        "ptbxl_to_cpsc2018_adaptation_curves": curves,
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fields: Iterable[str] | None = None) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    fieldnames = list(fields) if fields is not None else list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def direction_label(source: str, target: str) -> str:
    return f"{DISPLAY_DATASET[source]} → {DISPLAY_DATASET[target]}"


def style_axis(ax: plt.Axes) -> None:
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_model_comparison(rows: list[dict[str, Any]], fraction: int, output_dir: Path) -> None:
    indexed = index_rows(rows)
    labels = [direction_label(*direction) for direction in DIRECTIONS]
    positions = list(range(len(labels)))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10.2, 5.3))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.34)
    for offset, model in ((-width / 2, "gru"), (width / 2, "mamba")):
        values = [indexed[(*direction, model, fraction)]["test_macro_f1"] for direction in DIRECTIONS]
        bars = ax.bar([x + offset for x in positions], values, width, label=model.upper(), color=COLORS[model])
        ax.bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=2, fontsize=8, rotation=90)
    maximum = max(row["test_macro_f1"] for row in rows if row["fine_tuning_fraction_percent"] == fraction)
    ax.set_ylim(0, min(1.0, maximum + 0.12))
    ax.set_xticks(positions, labels, rotation=25, ha="right")
    ax.set_ylabel("Test Macro F1")
    ax.set_title(f"GRU vs Mamba at {fraction}% target-data fine-tuning")
    ax.legend(frameon=False, ncol=2)
    style_axis(ax)
    fig.text(0.5, 0.025, "Seed 42 only; bars have no uncertainty intervals.", ha="center", fontsize=8, color="#555555")
    save_figure(fig, output_dir, f"macro_f1_{fraction}pct_gru_vs_mamba")


def plot_fraction_change(changes: list[dict[str, Any]], output_dir: Path) -> None:
    labels = [direction_label(*direction) for direction in DIRECTIONS]
    positions = list(range(len(labels)))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10.2, 5.3))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.34)
    for offset, model in ((-width / 2, "gru"), (width / 2, "mamba")):
        values = [
            next(row["macro_f1_change"] for row in changes if row["source_dataset"] == source and row["target_dataset"] == target and row["model"] == model)
            for source, target in DIRECTIONS
        ]
        bars = ax.bar([x + offset for x in positions], values, width, label=model.upper(), color=COLORS[model])
        ax.bar_label(bars, labels=[f"{value:+.3f}" for value in values], padding=2, fontsize=8, rotation=90)
    ax.axhline(0, color="#333333", linewidth=0.9)
    ax.set_ylim(0, max(row["macro_f1_change"] for row in changes) * 1.20)
    ax.set_xticks(positions, labels, rotation=25, ha="right")
    ax.set_ylabel("Macro F1 change (100% − 10%)")
    ax.set_title("Effect of increasing target fine-tuning data from 10% to 100%")
    ax.legend(frameon=False, ncol=2)
    style_axis(ax)
    fig.text(0.5, 0.025, "Positive values favor 100% fine-tuning; seed 42 only.", ha="center", fontsize=8, color="#555555")
    save_figure(fig, output_dir, "macro_f1_change_10pct_to_100pct")


def plot_adaptation_curve(rows: list[dict[str, Any]], output_dir: Path) -> None:
    indexed = index_rows(rows)
    fractions = list(FULL_CURVE_FRACTIONS)
    metric_specs = (
        ("test_macro_f1", "Macro F1"),
        ("test_macro_auroc", "Macro AUROC"),
        ("test_macro_auprc", "Macro AUPRC"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.20, wspace=0.28)
    for ax, (metric, label) in zip(axes, metric_specs):
        all_values = []
        for model in MODELS:
            values = [indexed[(*FULL_CURVE_DIRECTION, model, fraction)][metric] for fraction in fractions]
            all_values.extend(values)
            ax.plot(fractions, values, marker="o", linewidth=2.0, markersize=5.5, color=COLORS[model], label=model.upper())
        spread = max(all_values) - min(all_values)
        padding = max(0.025, spread * 0.18)
        ax.set_ylim(max(0.0, min(all_values) - padding), min(1.0, max(all_values) + padding))
        ax.set_xscale("log")
        ax.set_xticks(fractions, [str(value) for value in fractions])
        ax.set_xlabel("Target training fraction (%)")
        ax.set_ylabel(label)
        ax.set_title(label)
        style_axis(ax)
    axes[0].legend(frameon=False, ncol=2, loc="best")
    fig.suptitle("PTB-XL → CPSC2018 adaptation curve", fontsize=13)
    fig.text(0.5, 0.025, "Fractions shown on a logarithmic x-axis; seed 42 only; no uncertainty intervals.", ha="center", fontsize=8, color="#555555")
    save_figure(fig, output_dir, "ptbxl_to_cpsc2018_adaptation_curve")


def format_markdown_table(headers: list[str], body: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in body)
    return "\n".join(lines)


def build_report(rows: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    audit = summary["audit"]
    means = summary["mean_macro_f1_across_six_directions"]
    report = [
        "# Phase 4 Complete Fine-tuning Analysis",
        "",
        "All values below were read from the saved `test_metrics.json` files. Raw `runs/phase4` artifacts were not modified or rerun. This is descriptive analysis of seed 42 only; no statistical significance is claimed.",
        "",
        "## Audit",
        "",
        f"Status: **{audit['status']}**. Expected experiments: {audit['expected_experiment_count']}; discovered metric files: {audit['discovered_test_metrics_count']}; unique identities: {audit['unique_experiment_count']}.",
        "",
        f"Required artifacts found across expected experiments: `test_metrics.json`={audit['required_artifact_counts_across_expected_experiments']['test_metrics.json']}, `best.pt`={audit['required_artifact_counts_across_expected_experiments']['best.pt']}, `last.pt`={audit['required_artifact_counts_across_expected_experiments']['last.pt']}.",
        "",
        f"Missing experiments: {len(audit['missing_expected_experiments'])}; duplicates: {len(audit['duplicate_experiments'])}; unexpected experiments: {len(audit['unexpected_experiments'])}.",
        "",
    ]
    if audit["issues"]:
        report.extend(["### Recorded anomalies", ""])
        report.extend(f"- `{issue['category']}` — `{issue['path']}`: {issue['detail']}" for issue in audit["issues"])
        report.append("")
    else:
        report.extend(["No missing/null/non-finite metrics, identity mismatches, seed/fraction errors, checkpoint epoch mismatches, incomplete histories, or sample-count inconsistencies were found.", ""])

    report.extend([
        "## Mean Macro F1 across six directions",
        "",
        format_markdown_table(
            ["Fine-tuning fraction", "GRU", "Mamba", "Mamba − GRU"],
            [[f"{fraction}%", f"{means[str(fraction)]['gru']:.6f}", f"{means[str(fraction)]['mamba']:.6f}", f"{means[str(fraction)]['mamba'] - means[str(fraction)]['gru']:+.6f}"] for fraction in COMMON_FRACTIONS],
        ),
        "",
    ])

    for fraction in COMMON_FRACTIONS:
        comparisons = summary["model_comparisons"][f"{fraction}_percent"]
        report.extend([
            f"## GRU vs Mamba at {fraction}%",
            "",
            format_markdown_table(
                ["Direction", "GRU F1", "Mamba F1", "Δ F1", "Winner", "Δ AUROC", "Δ AUPRC"],
                [[direction_label(row['source_dataset'], row['target_dataset']), f"{row['gru_macro_f1']:.6f}", f"{row['mamba_macro_f1']:.6f}", f"{row['mamba_minus_gru_macro_f1']:+.6f}", row['macro_f1_winner'].upper(), f"{row['mamba_minus_gru_macro_auroc']:+.6f}", f"{row['mamba_minus_gru_macro_auprc']:+.6f}"] for row in comparisons],
            ),
            "",
        ])

    changes = summary["fraction_changes_10_to_100"]
    report.extend([
        "## Change from 10% to 100%",
        "",
        format_markdown_table(
            ["Direction", "Model", "Δ F1", "Δ AUROC", "Δ AUPRC"],
            [[direction_label(row['source_dataset'], row['target_dataset']), row['model'].upper(), f"{row['macro_f1_change']:+.6f}", f"{row['macro_auroc_change']:+.6f}", f"{row['macro_auprc_change']:+.6f}"] for row in changes],
        ),
        "",
    ])

    report.extend(["## PTB-XL → CPSC2018 adaptation curve", ""])
    for curve in summary["ptbxl_to_cpsc2018_adaptation_curves"]:
        report.extend([
            f"### {curve['model'].upper()}",
            "",
            format_markdown_table(
                ["Fraction", "Macro F1", "Macro AUROC", "Macro AUPRC"],
                [[f"{point['fine_tuning_fraction_percent']}%", f"{point['macro_f1']:.6f}", f"{point['macro_auroc']:.6f}", f"{point['macro_auprc']:.6f}"] for point in curve["points"]],
            ),
            "",
            "Monotonic non-decreasing: " + ", ".join(f"{metric}={'yes' if value else 'no'}" for metric, value in curve["monotonic_non_decreasing"].items()) + ".",
            "",
        ])

    report.extend([
        "## Interpretation guardrails",
        "",
        "- Macro F1 is the primary comparison metric, with Macro AUROC and Macro AUPRC retained to detect metric-specific conclusions.",
        "- A single seed cannot estimate optimization or subset-sampling variability; differences are descriptive and must not be called statistically significant.",
        "- A regression in one metric does not necessarily imply regression in score ranking or calibration; the three metrics should be interpreted jointly.",
        "",
    ])
    return "\n".join(report)


def main() -> None:
    args = parse_args()
    run_root = args.run_root.resolve()
    output_dir = args.output_dir.resolve()
    if run_root == output_dir or run_root in output_dir.parents:
        raise ValueError("output directory must not be inside the raw Phase 4 run tree")
    output_dir.mkdir(parents=True, exist_ok=True)

    rows, audit = audit_all(run_root)
    if audit["missing_expected_experiments"] or audit["duplicate_experiments"] or audit["unexpected_experiments"]:
        raise RuntimeError("experiment identity audit failed; see console output")
    if any(not finite_number(row.get(field)) for row in rows for field in METRIC_FIELDS):
        raise RuntimeError("metric validation failed; refusing to analyze invalid values")

    summary = build_summary(rows, audit)
    comparisons = summary["model_comparisons"]["10_percent"] + summary["model_comparisons"]["100_percent"]
    changes = summary["fraction_changes_10_to_100"]
    write_csv(output_dir / "phase4_results_consolidated.csv", rows, CSV_FIELDS)
    write_csv(output_dir / "phase4_model_comparisons.csv", comparisons)
    write_csv(output_dir / "phase4_fraction_changes.csv", changes)
    with (output_dir / "phase4_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
    with (output_dir / "phase4_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2, allow_nan=False)
        handle.write("\n")
    (output_dir / "phase4_analysis_report.md").write_text(build_report(rows, summary), encoding="utf-8")

    plot_model_comparison(rows, 10, output_dir)
    plot_model_comparison(rows, 100, output_dir)
    plot_fraction_change(changes, output_dir)
    plot_adaptation_curve(rows, output_dir)

    print(json.dumps({
        "audit_status": audit["status"],
        "experiments": len(rows),
        "issues": len(audit["issues"]),
        "output_dir": relative_path(output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
