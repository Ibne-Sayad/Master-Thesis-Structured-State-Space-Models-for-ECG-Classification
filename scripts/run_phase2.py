"""Run Phase 2 in-domain baseline experiments."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.architecture_overrides import (
    add_architecture_override_args,
    apply_architecture_overrides,
    architecture_experiment_name,
    architecture_override_values,
)


DEFAULT_DATASETS = ["chapman_shaoxing", "cpsc2018", "ptbxl"]
DEFAULT_MODELS = ["resnet1d", "resnet50", "lstm", "mamba", "patchtst", "autoformer", "mamba_lstm"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 2 per-dataset in-domain baselines.")
    parser.add_argument("--config", default="configs/ecg_3_datasets.yaml")
    parser.add_argument("--datasets", "--dataset", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--models", "--model", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--output-root", default="runs/phase2")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true")
    add_architecture_override_args(parser)
    return parser.parse_args()


def optional_arg(command: list[str], name: str, value: int | str | None) -> None:
    if value is not None:
        command.extend([name, str(value)])


def read_metrics(output_dir: Path) -> dict[str, str | float | int]:
    metrics_path = output_dir / "test_metrics.json"
    if not metrics_path.exists():
        return {"status": "missing_test_metrics"}
    with metrics_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_summary(summary_path: Path, rows: list[dict[str, str | float | int]]) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    headers = sorted({key for row in rows for key in row})
    with summary_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    rows: list[dict[str, str | float | int]] = []
    architecture_overrides = architecture_override_values(args)
    if architecture_overrides and len(args.models) != 1:
        raise ValueError("Architecture overrides can only be used with one --model at a time.")

    with Path(args.config).open("r", encoding="utf-8") as file:
        base_config = yaml.safe_load(file)

    for dataset in args.datasets:
        for model in args.models:
            config = apply_architecture_overrides(base_config, model, architecture_overrides)
            experiment_name = architecture_experiment_name(
                model,
                config["models"][model],
                include_suffix=bool(architecture_overrides),
            )
            output_dir = output_root / dataset / experiment_name
            command = [
                args.python,
                "src/training/train.py",
                "--config",
                args.config,
                "--model",
                model,
                "--dataset",
                dataset,
                "--output-dir",
                str(output_dir),
            ]
            optional_arg(command, "--epochs", args.epochs)
            optional_arg(command, "--batch-size", args.batch_size)
            optional_arg(command, "--max-train-samples", args.max_train_samples)
            optional_arg(command, "--max-val-samples", args.max_val_samples)
            optional_arg(command, "--max-test-samples", args.max_test_samples)
            for key, value in architecture_overrides.items():
                optional_arg(command, f"--{key.replace('_', '-')}", value)

            print(" ".join(command))
            if not args.dry_run:
                subprocess.run(command, check=True)

            row = {
                "dataset": dataset,
                "model": model,
                "experiment_name": experiment_name,
                "output_dir": str(output_dir),
                **read_metrics(output_dir),
            }
            rows.append(row)
            write_summary(output_root / "summary.csv", rows)

    with (output_root / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(rows, file, indent=2)


if __name__ == "__main__":
    main()
