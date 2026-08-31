"""Run multiple existing Phase 4 experiments sequentially."""

from __future__ import annotations

import argparse
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any, Mapping

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.phase4 import (  # noqa: E402
    LABEL_EFFICIENCY_FRACTIONS,
    SUPPORTED_MODELS,
    experiment_output_dir,
    load_phase4_config,
    resolve_project_path,
)


PHASE4_RUNNER = PROJECT_ROOT / "scripts" / "slurm" / "phase4_finetune.slurm"
REQUIRED_FIELDS = ("model", "source", "target", "fraction", "seed")
SEPARATOR = "=" * 50


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--batch", required=True, help="Path to a Phase 4 batch YAML file.")
    return result


def configured_datasets(config: Mapping[str, Any]) -> frozenset[str]:
    phase2 = config.get("phase2")
    datasets = phase2.get("datasets") if isinstance(phase2, Mapping) else None
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("The existing configuration must define phase2.datasets")
    if not all(isinstance(dataset, str) and dataset for dataset in datasets):
        raise ValueError("phase2.datasets must contain non-empty dataset names")
    return frozenset(datasets)


def load_experiments(
    path: Path, accepted_datasets: frozenset[str]
) -> list[Mapping[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        document = yaml.safe_load(file)

    if not isinstance(document, Mapping):
        raise ValueError(f"Expected a YAML mapping in {path}")
    experiments = document.get("experiments")
    if not isinstance(experiments, list):
        raise ValueError(f"{path} must contain an experiments list")

    for index, experiment in enumerate(experiments, start=1):
        if not isinstance(experiment, Mapping):
            raise ValueError(f"Experiment {index} must be a mapping")
        missing = [field for field in REQUIRED_FIELDS if field not in experiment]
        if missing:
            raise ValueError(
                f"Experiment {index} is missing: {', '.join(missing)}"
            )
        for field in ("source", "target"):
            dataset = experiment[field]
            if dataset not in accepted_datasets:
                accepted = ", ".join(sorted(accepted_datasets))
                raise ValueError(
                    f"Experiment {index} has invalid {field} dataset "
                    f"{dataset!r}; accepted datasets: {accepted}"
                )
        if experiment["model"] not in SUPPORTED_MODELS:
            accepted = ", ".join(sorted(SUPPORTED_MODELS))
            raise ValueError(
                f"Experiment {index} has invalid model {experiment['model']!r}; "
                f"accepted models: {accepted}"
            )
        fraction = experiment["fraction"]
        if isinstance(fraction, bool) or not isinstance(fraction, int):
            raise ValueError(f"Experiment {index} fraction must be an integer")
        if fraction not in LABEL_EFFICIENCY_FRACTIONS:
            accepted = ", ".join(str(value) for value in LABEL_EFFICIENCY_FRACTIONS)
            raise ValueError(
                f"Experiment {index} has invalid fraction {fraction}; "
                f"accepted fractions: {accepted}"
            )
        seed = experiment["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(
                f"Experiment {index} seed must be a non-negative integer"
            )
    return experiments


def completed_output(
    experiment: Mapping[str, Any], config: Mapping[str, Any]
) -> Path:
    resolved = deepcopy(config)
    resolved["phase4"].update(
        {
            "model": experiment["model"],
            "source_dataset": experiment["source"],
            "target_dataset": experiment["target"],
            "target_fraction": experiment["fraction"],
            "random_seed": experiment["seed"],
        }
    )
    return experiment_output_dir(resolved) / "test_metrics.json"


def run_experiment(experiment: Mapping[str, Any]) -> None:
    environment = os.environ.copy()
    environment.update(
        {
            "MODEL": str(experiment["model"]),
            "SOURCE_DATASET": str(experiment["source"]),
            "TARGET_DATASET": str(experiment["target"]),
            "TARGET_FRACTION": str(experiment["fraction"]),
            "SEED": str(experiment["seed"]),
        }
    )
    subprocess.run(
        ["bash", str(PHASE4_RUNNER)],
        cwd=PROJECT_ROOT,
        env=environment,
        check=True,
    )


def format_elapsed(seconds: float) -> str:
    elapsed = int(seconds)
    hours, remainder = divmod(elapsed, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def print_experiment(
    index: int, total: int, experiment: Mapping[str, Any]
) -> None:
    print(SEPARATOR, flush=True)
    print(f"[{index}/{total}]", flush=True)
    print(f"Model: {str(experiment['model']).upper()}", flush=True)
    print(f"Source: {experiment['source']}", flush=True)
    print(f"Target: {experiment['target']}", flush=True)
    print(f"Fraction: {experiment['fraction']}%", flush=True)
    print(f"Seed: {experiment['seed']}", flush=True)
    print(SEPARATOR, flush=True)


def main() -> int:
    args = parser().parse_args()
    batch_path = Path(args.batch)
    if not batch_path.is_absolute():
        batch_path = PROJECT_ROOT / batch_path

    config_template = os.environ.get(
        "CONFIG_TEMPLATE", "configs/phase4_finetune.yaml"
    )
    config = load_phase4_config(resolve_project_path(config_template))
    experiments = load_experiments(batch_path, configured_datasets(config))
    completed = 0
    skipped = 0
    failed = 0
    batch_started = time.monotonic()

    for index, experiment in enumerate(experiments, start=1):
        print_experiment(index, len(experiments), experiment)

        if completed_output(experiment, config).is_file():
            print("SKIPPED (already completed)", flush=True)
            skipped += 1
            continue

        experiment_started = time.monotonic()
        try:
            run_experiment(experiment)
        except Exception:
            print("FAILED", flush=True)
            traceback.print_exc()
            failed += 1
        else:
            completed += 1
            print("SUCCESS", flush=True)
            print(
                f"elapsed={format_elapsed(time.monotonic() - experiment_started)}",
                flush=True,
            )

    print(SEPARATOR, flush=True)
    print(f"Completed: {completed}", flush=True)
    print(f"Skipped: {skipped}", flush=True)
    print(f"Failed: {failed}", flush=True)
    print(
        f"Total elapsed: {format_elapsed(time.monotonic() - batch_started)}",
        flush=True,
    )
    print(SEPARATOR, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
