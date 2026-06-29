"""Run Phase 3 Mamba cross-dataset evaluations sequentially."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_CHECKPOINTS = {
    "ptbxl": Path("results/architecture_search/ptbxl/mamba_d128_l6/best.pt"),
    "cpsc2018": Path("results/architecture_search/cpsc2018/mamba_d128_l6_s16/best.pt"),
    "chapman_shaoxing": Path("results/architecture_search/chapman_shaoxing/mamba_d128_l6_s16/best.pt"),
}
TARGET_DATASETS = ("ptbxl", "cpsc2018", "chapman_shaoxing")
SUMMARY_COLUMNS = (
    "model",
    "source_dataset",
    "target_dataset",
    "macro_f1",
    "micro_f1",
    "macro_auroc",
    "macro_auprc",
    "loss",
    "json_path",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 3 Mamba cross-dataset evaluation.")
    parser.add_argument("--config", default="configs/ecg_3_datasets.yaml")
    parser.add_argument("--sources", nargs="+", default=None, help="Optional source dataset filters.")
    parser.add_argument("--targets", nargs="+", default=None, help="Optional target dataset filters.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-dir", default="results/phase3_cross_dataset/mamba")
    parser.add_argument("--summary", default="results/phase3_cross_dataset/mamba_summary.csv")
    parser.add_argument("--python", default=sys.executable)
    return parser.parse_args()


def validate_choices(values: list[str] | None, valid_values: set[str], label: str) -> list[str]:
    if values is None:
        return sorted(valid_values)
    invalid_values = sorted(set(values) - valid_values)
    if invalid_values:
        valid_text = ", ".join(sorted(valid_values))
        invalid_text = ", ".join(invalid_values)
        raise ValueError(f"Invalid {label}: {invalid_text}. Valid choices: {valid_text}")
    return values


def metric_value(result: dict, split: str, metric: str) -> float | str:
    return result.get(f"{split}_{metric}", "")


def summary_row(
    source_dataset: str,
    target_dataset: str,
    json_path: Path,
    split: str,
) -> dict[str, str | float]:
    row: dict[str, str | float] = {
        "model": "mamba",
        "source_dataset": source_dataset,
        "target_dataset": target_dataset,
        "macro_f1": "",
        "micro_f1": "",
        "macro_auroc": "",
        "macro_auprc": "",
        "loss": "",
        "json_path": str(json_path),
    }

    with json_path.open("r", encoding="utf-8") as file:
        result = json.load(file)

    if result.get("status") == "failed":
        return row

    row.update(
        {
            "macro_f1": metric_value(result, split, "macro_f1"),
            "micro_f1": metric_value(result, split, "micro_f1"),
            "macro_auroc": metric_value(result, split, "macro_auroc"),
            "macro_auprc": metric_value(result, split, "macro_auprc"),
            "loss": metric_value(result, split, "loss"),
        }
    )
    return row


def write_summary(summary_path: Path, rows: list[dict[str, str | float]]) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_error_json(
    json_path: Path,
    source_dataset: str,
    target_dataset: str,
    checkpoint_path: Path,
    split: str,
    error: str,
) -> None:
    result = {
        "model": "mamba",
        "source_dataset": source_dataset,
        "dataset": target_dataset,
        "split": split,
        "checkpoint": str(checkpoint_path),
        "status": "failed",
        "error": error,
    }
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    summary_path = Path(args.summary)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_datasets = validate_choices(args.sources, set(SOURCE_CHECKPOINTS), "source dataset")
    target_datasets = validate_choices(args.targets, set(TARGET_DATASETS), "target dataset")

    rows: list[dict[str, str | float]] = []
    total = len(source_datasets) * len(target_datasets)
    completed = 0

    for source_dataset in source_datasets:
        checkpoint_path = SOURCE_CHECKPOINTS[source_dataset]
        for target_dataset in target_datasets:
            completed += 1
            json_path = output_dir / f"mamba_{source_dataset}_to_{target_dataset}.json"
            command = [
                args.python,
                "scripts/evaluate_checkpoint.py",
                "--config",
                args.config,
                "--model",
                "mamba",
                "--dataset",
                target_dataset,
                "--checkpoint",
                str(checkpoint_path),
                "--split",
                args.split,
                "--batch-size",
                str(args.batch_size),
                "--output",
                str(json_path),
            ]

            print(
                f"[{completed}/{total}] mamba {source_dataset} -> {target_dataset}",
                flush=True,
            )
            print(" ".join(command), flush=True)
            try:
                subprocess.run(command, cwd=PROJECT_ROOT, check=True)
                rows.append(summary_row(source_dataset, target_dataset, json_path, args.split))
                print(f"  succeeded: {json_path}", flush=True)
            except Exception as exc:
                error = str(exc)
                write_error_json(json_path, source_dataset, target_dataset, checkpoint_path, args.split, error)
                rows.append(summary_row(source_dataset, target_dataset, json_path, args.split))
                print(f"  failed: {error}", flush=True)
            finally:
                write_summary(summary_path, rows)
                print(f"  updated summary: {summary_path}", flush=True)

    print(f"wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
