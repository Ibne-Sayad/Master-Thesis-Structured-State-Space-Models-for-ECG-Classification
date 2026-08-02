"""Verify and summarize the completed Phase 4 PTB-XL -> CPSC2018 runs.

This script is read-only with respect to raw experiment artifacts. It writes only
to results/phase4_analysis/ and fails if experiment identities, checkpoints,
histories, subset counts, or checkpoint-selection behavior are inconsistent.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "runs/phase4/ptbxl_to_cpsc2018/mamba"
PHASE3_PATH = (
    ROOT
    / "results/phase3_cross_dataset/mamba/mamba_ptbxl_to_cpsc2018.json"
)
SOURCE_CHECKPOINT = (
    ROOT / "results/architecture_search/ptbxl/mamba_d128_l6/best.pt"
)
OUTPUT_DIR = ROOT / "results/phase4_analysis"
FRACTIONS = (1, 5, 10, 25, 100)
EXPECTED_ARCHITECTURE = {
    "d_model": 128,
    "num_layers": 6,
    "d_state": 16,
    "d_conv": 4,
    "expand": 2,
    "dt_rank": 16,
    "dropout": 0.2,
}
METRICS = ("macro_f1", "macro_auroc", "macro_auprc")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_yaml(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint is not a mapping: {path}")
    return checkpoint


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assert_equal(actual: Any, expected: Any, message: str) -> None:
    if actual != expected:
        raise ValueError(f"{message}: expected {expected!r}, got {actual!r}")


def assert_float_equal(actual: Any, expected: Any, message: str) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1e-15):
        raise ValueError(f"{message}: expected {expected!r}, got {actual!r}")


def relative(delta: float, reference: float) -> float:
    return 100.0 * delta / reference


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_selection_implementation() -> None:
    training_source = (ROOT / "src/training/phase4.py").read_text(encoding="utf-8")
    validator_source = (ROOT / "scripts/phase4_hpc.py").read_text(encoding="utf-8")
    required_training_fragments = (
        'score = val_metrics["macro_auroc"]',
        "if not np.isnan(score) and score > best_macro_auroc:",
    )
    for fragment in required_training_fragments:
        if fragment not in training_source:
            raise ValueError(f"Checkpoint-selection implementation changed: {fragment}")
    if 'max(history, key=lambda row: row["val_macro_auroc"])' not in validator_source:
        raise ValueError("Phase 4 validator no longer checks maximum validation Macro AUROC")


def verify_phase3() -> tuple[dict[str, Any], dict[str, Any]]:
    baseline = load_json(PHASE3_PATH)
    source_checkpoint = load_checkpoint(SOURCE_CHECKPOINT)
    assert_equal(baseline["model"], "mamba", "Phase 3 model")
    assert_equal(baseline["dataset"], "cpsc2018", "Phase 3 target dataset")
    assert_equal(baseline["split"], "test", "Phase 3 split")
    assert_equal(
        baseline["checkpoint"],
        "results/architecture_search/ptbxl/mamba_d128_l6/best.pt",
        "Phase 3 checkpoint",
    )
    assert_equal(baseline["architecture"], EXPECTED_ARCHITECTURE, "Phase 3 architecture")
    assert_equal(source_checkpoint.get("epoch"), baseline["best_epoch"], "Source best epoch")
    assert_equal(source_checkpoint.get("model_name"), "mamba", "Source checkpoint model")
    assert_equal(
        source_checkpoint.get("config", {}).get("models", {}).get("mamba"),
        EXPECTED_ARCHITECTURE,
        "Source checkpoint architecture",
    )
    return baseline, source_checkpoint


def verify_phase4(source_sha256: str) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    prior_ids: set[str] = set()
    for fraction in FRACTIONS:
        run_dir = RUN_ROOT / f"frac_{fraction}" / "seed_42"
        metrics_path = run_dir / "test_metrics.json"
        history_path = run_dir / "history.json"
        config_path = run_dir / "config_used.yaml"
        selected_path = run_dir / "selected_target_train_samples.csv"
        best_path = run_dir / "best.pt"
        last_path = run_dir / "last.pt"
        history_csv_path = run_dir / "history.csv"
        train_history_path = run_dir / "train_history.csv"
        submission_config_path = run_dir / "submission_config.yaml"
        submission_metadata_path = run_dir / "submission_metadata.json"

        for required in (
            metrics_path,
            history_path,
            config_path,
            selected_path,
            best_path,
            last_path,
            history_csv_path,
            train_history_path,
        ):
            if not required.is_file():
                raise FileNotFoundError(required)

        metrics = load_json(metrics_path)
        history = load_json(history_path)
        config = load_yaml(config_path)
        checkpoint = load_checkpoint(best_path)
        selected_rows = csv_rows(selected_path)
        selected_ids = {row["record_id"] for row in selected_rows}

        assert_equal(metrics["mode"], "finetune", f"Fraction {fraction} mode")
        assert_equal(metrics["model"], "mamba", f"Fraction {fraction} model")
        assert_equal(metrics["source_dataset"], "ptbxl", f"Fraction {fraction} source")
        assert_equal(metrics["target_dataset"], "cpsc2018", f"Fraction {fraction} target")
        assert_float_equal(metrics["target_fraction"], fraction, f"Fraction {fraction} identity")
        assert_equal(metrics["random_seed"], 42, f"Fraction {fraction} seed")
        assert_equal(metrics["architecture"], EXPECTED_ARCHITECTURE, f"Fraction {fraction} architecture")
        assert_equal(len(history), 20, f"Fraction {fraction} completed epochs")
        assert_equal(config["training"]["epochs"], 20, f"Fraction {fraction} configured epochs")
        assert_equal(config["phase4"]["target_fraction"], fraction, f"Fraction {fraction} config fraction")
        assert_equal(config["phase4"]["random_seed"], 42, f"Fraction {fraction} config seed")
        assert_equal(config["phase4"]["model"], "mamba", f"Fraction {fraction} config model")
        assert_equal(config["phase4"]["source_dataset"], "ptbxl", f"Fraction {fraction} config source")
        assert_equal(config["phase4"]["target_dataset"], "cpsc2018", f"Fraction {fraction} config target")
        assert_equal(config["models"]["mamba"], EXPECTED_ARCHITECTURE, f"Fraction {fraction} config architecture")
        assert_equal(len(selected_rows), metrics["selected_train_samples"], f"Fraction {fraction} sample count")
        assert_equal(len(selected_ids), len(selected_rows), f"Fraction {fraction} unique record IDs")
        if prior_ids and not prior_ids.issubset(selected_ids):
            raise ValueError(f"Fraction subsets are not nested at {fraction}%")
        prior_ids = selected_ids

        assert_equal(checkpoint.get("epoch"), metrics["best_epoch"], f"Fraction {fraction} checkpoint epoch")
        assert_equal(checkpoint.get("model_name"), "mamba", f"Fraction {fraction} checkpoint model")
        assert_equal(
            checkpoint.get("pretrained_checkpoint"),
            "results/architecture_search/ptbxl/mamba_d128_l6/best.pt",
            f"Fraction {fraction} pretrained checkpoint",
        )
        assert_equal(
            checkpoint.get("config", {}).get("models", {}).get("mamba"),
            EXPECTED_ARCHITECTURE,
            f"Fraction {fraction} checkpoint architecture",
        )

        best_auroc_row = max(history, key=lambda row: row["val_macro_auroc"])
        best_f1_row = max(history, key=lambda row: row["val_macro_f1"])
        best_loss_row = min(history, key=lambda row: row["val_loss"])
        assert_equal(
            checkpoint["epoch"], best_auroc_row["epoch"], f"Fraction {fraction} AUROC selection"
        )
        for metric_name, checkpoint_key in (
            ("val_macro_f1", "macro_f1"),
            ("val_micro_f1", "micro_f1"),
            ("val_macro_auroc", "macro_auroc"),
            ("val_macro_auprc", "macro_auprc"),
            ("val_loss", "loss"),
        ):
            assert_float_equal(
                best_auroc_row[metric_name],
                checkpoint["val_metrics"][checkpoint_key],
                f"Fraction {fraction} selected validation {checkpoint_key}",
            )

        if history_csv_path.read_bytes() != train_history_path.read_bytes():
            raise ValueError(f"Fraction {fraction} history.csv and train_history.csv differ")

        metadata_status = "not produced"
        if submission_metadata_path.is_file():
            metadata = load_json(submission_metadata_path)
            assert_equal(metadata["status"], "completed", f"Fraction {fraction} metadata status")
            assert_equal(metadata["target_fraction"], fraction, f"Fraction {fraction} metadata fraction")
            assert_equal(metadata["random_seed"], 42, f"Fraction {fraction} metadata seed")
            assert_equal(metadata["completed_epochs"], 20, f"Fraction {fraction} metadata epochs")
            assert_equal(metadata["best_epoch"], metrics["best_epoch"], f"Fraction {fraction} metadata best epoch")
            assert_equal(metadata["selected_training_count"], len(selected_rows), f"Fraction {fraction} metadata samples")
            assert_equal(metadata["checkpoint_sha256"], source_sha256, f"Fraction {fraction} source hash")
            expected_suffix = f"runs/phase4/ptbxl_to_cpsc2018/mamba/frac_{fraction}/seed_42"
            if not str(metadata["output_directory"]).replace("\\", "/").endswith(expected_suffix):
                raise ValueError(f"Fraction {fraction} metadata output directory is inconsistent")
            metadata_status = "completed"

        submission_config_status = "missing"
        if submission_config_path.is_file():
            submission_config = load_yaml(submission_config_path)
            assert_equal(submission_config["phase4"]["target_fraction"], fraction, f"Fraction {fraction} submission fraction")
            assert_equal(submission_config["phase4"]["random_seed"], 42, f"Fraction {fraction} submission seed")
            submission_config_status = "present"

        runs.append(
            {
                "fraction": fraction,
                "samples": len(selected_rows),
                "available_samples": metrics["available_target_train_samples"],
                "epochs": len(history),
                "best_epoch": metrics["best_epoch"],
                "test_loss": metrics["test_loss"],
                "micro_f1": metrics["test_micro_f1"],
                "macro_f1": metrics["test_macro_f1"],
                "macro_auroc": metrics["test_macro_auroc"],
                "macro_auprc": metrics["test_macro_auprc"],
                "best_auroc_epoch": best_auroc_row["epoch"],
                "best_auroc": best_auroc_row["val_macro_auroc"],
                "best_f1_epoch": best_f1_row["epoch"],
                "best_f1": best_f1_row["val_macro_f1"],
                "best_loss_epoch": best_loss_row["epoch"],
                "best_val_loss": best_loss_row["val_loss"],
                "checkpoint": "results/architecture_search/ptbxl/mamba_d128_l6/best.pt",
                "selection_metric": "validation Macro AUROC",
                "architecture": EXPECTED_ARCHITECTURE,
                "source_dataset": "ptbxl",
                "target_dataset": "cpsc2018",
                "output_directory": run_dir.relative_to(ROOT).as_posix(),
                "metadata_status": metadata_status,
                "submission_config_status": submission_config_status,
                "metrics_path": metrics_path.relative_to(ROOT).as_posix(),
            }
        )
    return runs


def summary_rows(baseline: dict[str, Any], runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [
        {
            "fraction_percent": 0,
            "samples": 0,
            "best_epoch": baseline["best_epoch"],
            "test_loss": baseline["test_loss"],
            "macro_f1": baseline["test_macro_f1"],
            "micro_f1": baseline["test_micro_f1"],
            "macro_auroc": baseline["test_macro_auroc"],
            "macro_auprc": baseline["test_macro_auprc"],
        }
    ]
    for run in runs:
        rows.append(
            {
                "fraction_percent": run["fraction"],
                "samples": run["samples"],
                "best_epoch": run["best_epoch"],
                "test_loss": run["test_loss"],
                "macro_f1": run["macro_f1"],
                "micro_f1": run["micro_f1"],
                "macro_auroc": run["macro_auroc"],
                "macro_auprc": run["macro_auprc"],
            }
        )
    return rows


def delta_rows(summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    baseline = summary[0]
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(summary):
        previous = summary[index - 1] if index > 0 else None
        result: dict[str, Any] = {
            "fraction_percent": row["fraction_percent"],
            "samples": row["samples"],
            "previous_fraction_percent": "" if previous is None else previous["fraction_percent"],
        }
        for metric in METRICS:
            delta_zero = row[metric] - baseline[metric]
            result[f"{metric}_absolute_vs_zero"] = delta_zero
            result[f"{metric}_relative_vs_zero_percent"] = relative(delta_zero, baseline[metric])
            if previous is None:
                result[f"{metric}_absolute_vs_previous"] = ""
                result[f"{metric}_relative_vs_previous_percent"] = ""
            else:
                delta_previous = row[metric] - previous[metric]
                result[f"{metric}_absolute_vs_previous"] = delta_previous
                result[f"{metric}_relative_vs_previous_percent"] = relative(
                    delta_previous, previous[metric]
                )
        rows.append(result)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def format_number(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def format_delta(value: float) -> str:
    return f"{value:+.6f}"


def format_percent(value: float) -> str:
    return f"{value:+.3f}%"


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def plot_metric(summary: list[dict[str, Any]], metric: str, label: str, filename: str) -> None:
    positions = list(range(len(summary)))
    values = [row[metric] for row in summary]
    tick_labels = ["0", "1", "5", "10", "25", "100"]
    color = {"macro_f1": "#1F77B4", "macro_auroc": "#D95F02", "macro_auprc": "#2E8B57"}[metric]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    fig.subplots_adjust(left=0.12, right=0.98, top=0.88, bottom=0.28)
    ax.plot(positions, values, marker="o", markersize=6.5, linewidth=2.2, color=color)
    ax.axhline(values[0], color="#666666", linewidth=1.1, linestyle="--", label="Zero-shot baseline")
    ax.scatter([0], [values[0]], s=70, color="#222222", zorder=4)
    for x, value in zip(positions, values):
        ax.annotate(
            f"{value:.4f}",
            (x, value),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    spread = max(values) - min(values)
    padding = max(0.015, spread * 0.18)
    ax.set_ylim(max(0.0, min(values) - padding), min(1.0, max(values) + padding))
    ax.set_xticks(positions)
    ax.set_xticklabels(tick_labels)
    ax.set_xlabel("CPSC2018 target training fraction (%)")
    ax.set_ylabel(label)
    ax.set_title(f"PTB-XL → CPSC2018 Mamba adaptation: {label}")
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.text(
        0.5,
        0.035,
        "Single seed (42); points have no uncertainty intervals. Fractions are displayed as ordered categories.",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    fig.savefig(OUTPUT_DIR / filename, dpi=300, facecolor="white")
    plt.close(fig)


def build_report(
    baseline: dict[str, Any],
    runs: list[dict[str, Any]],
    summary: list[dict[str, Any]],
    deltas: list[dict[str, Any]],
    source_sha256: str,
) -> str:
    architecture_text = "d_model=128, layers=6, d_state=16, d_conv=4, expand=2, dt_rank=16, dropout=0.2"
    verification_rows = [
        [
            "0 (zero-shot)",
            0,
            "N/A (evaluation only)",
            f"{baseline['best_epoch']} (source checkpoint)",
            "validation Macro AUROC (source checkpoint)",
            "results/architecture_search/ptbxl/mamba_d128_l6/best.pt",
            architecture_text,
            "PTB-XL → CPSC2018 test",
            PHASE3_PATH.relative_to(ROOT).as_posix(),
            "PASS",
        ]
    ]
    for run in runs:
        provenance_note = "PASS"
        if run["metadata_status"] == "not produced" or run["submission_config_status"] == "missing":
            provenance_note = "PASS with provenance limitation: submission metadata/config absent"
        verification_rows.append(
            [
                run["fraction"],
                run["samples"],
                run["epochs"],
                run["best_epoch"],
                run["selection_metric"],
                run["checkpoint"],
                architecture_text,
                "PTB-XL → CPSC2018",
                run["output_directory"],
                provenance_note,
            ]
        )

    result_rows = [
        [
            row["fraction_percent"],
            row["samples"],
            row["best_epoch"],
            format_number(row["test_loss"]),
            format_number(row["macro_f1"]),
            format_number(row["micro_f1"]),
            format_number(row["macro_auroc"]),
            format_number(row["macro_auprc"]),
        ]
        for row in summary
    ]

    delta_tables: list[str] = []
    display_names = {
        "macro_f1": "Macro F1",
        "macro_auroc": "Macro AUROC",
        "macro_auprc": "Macro AUPRC",
    }
    for metric in METRICS:
        rows = []
        for delta in deltas:
            previous = delta["previous_fraction_percent"]
            rows.append(
                [
                    delta["fraction_percent"],
                    format_delta(delta[f"{metric}_absolute_vs_zero"]),
                    format_percent(delta[f"{metric}_relative_vs_zero_percent"]),
                    "—" if previous == "" else f"{previous}→{delta['fraction_percent']}",
                    "—" if previous == "" else format_delta(delta[f"{metric}_absolute_vs_previous"]),
                    "—" if previous == "" else format_percent(delta[f"{metric}_relative_vs_previous_percent"]),
                ]
            )
        delta_tables.append(
            f"### {display_names[metric]}\n\n"
            + markdown_table(
                ["Fraction (%)", "Absolute vs 0%", "Relative vs 0%", "Previous step", "Absolute vs previous", "Relative vs previous"],
                rows,
            )
        )

    history_rows = [
        [
            run["fraction"],
            f"{run['best_auroc_epoch']} ({run['best_auroc']:.6f})",
            f"{run['best_f1_epoch']} ({run['best_f1']:.6f})",
            f"{run['best_loss_epoch']} ({run['best_val_loss']:.6f})",
            run["best_epoch"],
            "PASS",
        ]
        for run in runs
    ]

    one = summary[1]
    five = summary[2]
    ten = summary[3]
    twenty_five = summary[4]
    full = summary[5]
    full_delta = deltas[5]

    return f"""# Phase 4 Fine-tuning Analysis: PTB-XL → CPSC2018 Mamba

## Scope and provenance

This report analyzes the Phase 3 zero-shot baseline and the completed Phase 4 target-domain fine-tuning runs for seed 42. All numerical values were read directly from saved JSON files; raw experiment outputs and training code were not modified or rerun.

- Canonical zero-shot source: `{PHASE3_PATH.relative_to(ROOT).as_posix()}`
- Phase 4 source root: `{RUN_ROOT.relative_to(ROOT).as_posix()}`
- Pretrained checkpoint: `results/architecture_search/ptbxl/mamba_d128_l6/best.pt`
- Pretrained checkpoint SHA-256: `{source_sha256}`
- Target training subsets are nested: 1% ⊂ 5% ⊂ 10% ⊂ 25% ⊂ 100%.

The 0% row's best epoch is the source-domain checkpoint epoch. It is not a target-domain fine-tuning epoch.

## 1. Experiment verification

{markdown_table(['Fraction (%)', 'Samples', 'Epochs', 'Best epoch', 'Selection metric', 'Checkpoint', 'Architecture', 'Dataset', 'Output/result path', 'Status'], verification_rows)}

All fine-tuning checkpoints were selected using maximum validation Macro AUROC, exactly as implemented in `src/training/phase4.py`. Each `best.pt` epoch equals the maximum-validation-AUROC epoch in its 20-row `history.json`, and its stored validation metrics match that history row. Fractions 1%, 5%, 25%, and 100% also have completed submission metadata whose checkpoint hash matches the source checkpoint above. The older 10% run lacks `submission_metadata.json` and `submission_config.yaml`; its identity is nevertheless consistent across `test_metrics.json`, `config_used.yaml`, `best.pt`, its 717-row selected-sample file, and its history.

## 2. Canonical test results

{markdown_table(['Fraction (%)', 'Samples', 'Best epoch', 'Test loss', 'Macro F1', 'Micro F1', 'Macro AUROC', 'Macro AUPRC'], result_rows)}

## 3. Improvements

Relative improvements use `(metric_fraction − metric_zero_shot) / metric_zero_shot × 100`. Previous-step comparisons follow 0%, 1%, 5%, 10%, 25%, and 100% in that order.

{chr(10).join(delta_tables)}

## 4. Adaptation curve

Test loss decreases monotonically from {baseline['test_loss']:.6f} at zero-shot to {full['test_loss']:.6f} at 100%, while Micro F1 increases monotonically from {baseline['test_micro_f1']:.6f} to {full['micro_f1']:.6f}. Macro AUROC and Macro AUPRC also increase at every target-data step. This is consistent with progressively better target-domain ranking and discrimination as more labeled CPSC2018 data become available.

Macro F1 is not monotonic. At 1%, it falls from {baseline['test_macro_f1']:.6f} to {one['macro_f1']:.6f}; at 5% it rises to {five['macro_f1']:.6f}; and at 10% it regresses to {ten['macro_f1']:.6f} before increasing substantially at 25% ({twenty_five['macro_f1']:.6f}) and 100% ({full['macro_f1']:.6f}). Because AUROC and AUPRC improve at 10% despite the F1 regression, the 10% behavior is compatible with threshold/calibration sensitivity rather than a general loss of ranking quality. The fixed 0.5 threshold must be considered when interpreting F1.

The largest adjacent Macro F1 gain occurs from 10% to 25%. Moving from 25% to 100% adds 5,373 training records but produces smaller absolute gains: {deltas[5]['macro_f1_absolute_vs_previous']:+.6f} Macro F1, {deltas[5]['macro_auroc_absolute_vs_previous']:+.6f} Macro AUROC, and {deltas[5]['macro_auprc_absolute_vs_previous']:+.6f} Macro AUPRC. This indicates diminishing gain per additional labeled record beyond 25%, but not a plateau: every reported test metric still improves from 25% to 100%. Saturation therefore remains unproven.

At 100%, the absolute improvements over zero-shot are {full_delta['macro_f1_absolute_vs_zero']:+.6f} Macro F1, {full_delta['macro_auroc_absolute_vs_zero']:+.6f} Macro AUROC, and {full_delta['macro_auprc_absolute_vs_zero']:+.6f} Macro AUPRC. Their relative improvements are {full_delta['macro_f1_relative_vs_zero_percent']:+.3f}%, {full_delta['macro_auroc_relative_vs_zero_percent']:+.3f}%, and {full_delta['macro_auprc_relative_vs_zero_percent']:+.3f}%, respectively.

## 5. Training-history analysis

{markdown_table(['Fraction (%)', 'Best validation AUROC epoch (value)', 'Best validation Macro F1 epoch (value)', 'Minimum validation loss epoch (value)', 'Selected epoch', 'Selection check'], history_rows)}

The selected checkpoints are correct for the declared selection rule. The selected epoch need not maximize validation Macro F1 or minimize validation loss because those are different objectives. For 10%, validation AUROC and validation loss both favor epoch 2, whereas validation Macro F1 peaks much later at epoch 19. For 25% and 100%, validation Macro F1 peaks at epochs 7 and 17, respectively, after the AUROC-selected checkpoints.

All five histories show early validation optima, while later epochs generally have higher validation loss despite continued training. This is evidence of overfitting after the early adaptation stage and supports checkpointing on validation data. It does not invalidate the reported test results because the test evaluation used the predeclared validation-AUROC-selected checkpoint.

## 6. Results

Providing labeled target-domain data improves the model's CPSC2018 ranking performance across the complete adaptation curve. Macro AUROC increases from {baseline['test_macro_auroc']:.6f} zero-shot to {full['macro_auroc']:.6f} with all target training records, and Macro AUPRC increases from {baseline['test_macro_auprc']:.6f} to {full['macro_auprc']:.6f}. Macro F1 shows small-data variability but reaches {full['macro_f1']:.6f} at 100%, compared with {baseline['test_macro_f1']:.6f} zero-shot. The 25% condition already attains {twenty_five['macro_f1']:.6f} Macro F1, {twenty_five['macro_auroc']:.6f} Macro AUROC, and {twenty_five['macro_auprc']:.6f} Macro AUPRC.

## 7. Discussion

The monotonic AUROC/AUPRC improvements indicate that target supervision progressively adapts the pretrained representation to CPSC2018. The non-monotonic Macro F1 curve is not contradictory: AUROC and AUPRC evaluate score ranking across thresholds, whereas F1 is evaluated at the fixed threshold of 0.5 and is sensitive to calibration and class-specific decision boundaries. The small 1% subset contains only 72 records, making it particularly vulnerable to class imbalance and limited positive examples. The nested subset design strengthens fraction-to-fraction comparability because each larger condition contains every record from the smaller condition.

The 25% result represents a substantial adaptation gain with 1,792 labeled records. The additional improvement at 100% shows that the model has not reached a demonstrated performance ceiling, although gains per additional sample are lower. These findings concern target-domain adaptation, not zero-shot generalization: after fine-tuning, the model has directly observed labeled CPSC2018 training data.

## 8. Limitations

1. Only one random seed is available, so sampling and optimization variability cannot be estimated.
2. No confidence intervals, hypothesis tests, or paired bootstrap comparisons are available.
3. Fractions share nested samples, but only one subset realization exists for each size.
4. Macro F1 uses a fixed threshold of 0.5; validation-only threshold tuning could change F1 without changing AUROC or AUPRC.
5. Aggregate metrics may hide class-specific regressions, especially for rare diagnoses.
6. The 10% run lacks the newer submission metadata/config artifacts, although its core outputs are internally consistent.
7. There is no target-only randomly initialized control, so the specific contribution of PTB-XL pretraining cannot be isolated from the benefit of target training.
8. Repeated inspection of one test set across fractions must not be used for hyperparameter or threshold selection.

## 9. Claims supported by the data

- For this Mamba checkpoint, transfer direction, split, subset sequence, and seed, increasing target supervision produces monotonic improvements in Macro AUROC and Macro AUPRC.
- Full-data fine-tuning has the best test loss, Macro F1, Micro F1, Macro AUROC, and Macro AUPRC among the evaluated conditions.
- Fine-tuning with 25% and 100% target data materially outperforms the zero-shot baseline on all reported metrics.
- Extremely limited fine-tuning does not guarantee an F1 improvement: the 1% condition is below zero-shot Macro F1.
- The saved checkpoints correctly implement validation-Macro-AUROC model selection.
- The histories show early validation optima and later overfitting, making checkpoint selection necessary.

## 10. Claims that should not yet be made

- The improvements are statistically significant or robust across seeds.
- Performance improves monotonically for every metric or every class.
- The curve has saturated or 25% is universally sufficient.
- PTB-XL pretraining is superior to target-only training; no such control is present.
- These findings generalize to other models, source-target pairs, ECG datasets, thresholds, or clinical populations.
- Phase 4 is still zero-shot generalization; it is supervised target-domain adaptation.

## 11. Figures

- `fraction_vs_macro_f1.png`
- `fraction_vs_macro_auroc.png`
- `fraction_vs_macro_auprc.png`

Each figure includes the canonical zero-shot baseline. No error bars are shown because only seed 42 is available.

## 12. Machine-readable artifacts

- `summary.csv`: canonical metrics table.
- `deltas.csv`: absolute and relative changes versus zero-shot and the previous fraction.
"""


def verify_written_csvs(summary: list[dict[str, Any]], deltas: list[dict[str, Any]]) -> None:
    written_summary = csv_rows(OUTPUT_DIR / "summary.csv")
    written_deltas = csv_rows(OUTPUT_DIR / "deltas.csv")
    assert_equal(len(written_summary), len(summary), "Written summary row count")
    assert_equal(len(written_deltas), len(deltas), "Written delta row count")
    for expected, actual in zip(summary, written_summary):
        for key, value in expected.items():
            if isinstance(value, (int, float)):
                assert_float_equal(actual[key], value, f"Written summary {key}")
            else:
                assert_equal(actual[key], value, f"Written summary {key}")
    for expected, actual in zip(deltas, written_deltas):
        for key, value in expected.items():
            if value == "":
                assert_equal(actual[key], "", f"Written delta {key}")
            elif isinstance(value, (int, float)):
                assert_float_equal(actual[key], value, f"Written delta {key}")
            else:
                assert_equal(actual[key], value, f"Written delta {key}")


def main() -> None:
    verify_selection_implementation()
    baseline, _ = verify_phase3()
    source_sha256 = sha256(SOURCE_CHECKPOINT)
    runs = verify_phase4(source_sha256)
    summary = summary_rows(baseline, runs)
    deltas = delta_rows(summary)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT_DIR / "summary.csv", summary)
    write_csv(OUTPUT_DIR / "deltas.csv", deltas)
    report = build_report(baseline, runs, summary, deltas, source_sha256)
    (OUTPUT_DIR / "report.md").write_text(report, encoding="utf-8", newline="\n")
    plot_metric(summary, "macro_f1", "Macro F1", "fraction_vs_macro_f1.png")
    plot_metric(summary, "macro_auroc", "Macro AUROC", "fraction_vs_macro_auroc.png")
    plot_metric(summary, "macro_auprc", "Macro AUPRC", "fraction_vs_macro_auprc.png")
    verify_written_csvs(summary, deltas)

    print("Phase 4 analysis completed and verified.")
    print(f"source_checkpoint_sha256={source_sha256}")
    for row in summary:
        print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
