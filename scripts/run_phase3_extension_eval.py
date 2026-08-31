"""Run the approved Phase 3 external zero-shot extension evaluations."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = Path("results/phase3_cross_dataset_extension")
LEGACY_OUTPUT_ROOT = Path("results/phase3_cross_dataset")
DATASETS = ("ptbxl", "cpsc2018", "chapman_shaoxing")
MODELS = (
    "resnet1d",
    "gru_mamba",
    "mamba_gru",
    "resnet1d_mamba",
    "mamba_resnet1d",
)
CHECKPOINTS: dict[str, dict[str, Path]] = {
    "resnet1d": {
        dataset: Path("runs/phase2") / dataset / "resnet1d/best.pt"
        for dataset in DATASETS
    },
    **{
        model: {
            dataset: Path("runs/Phase 4.1/hybrids") / dataset / model / "best.pt"
            for dataset in DATASETS
        }
        for model in MODELS[1:]
    },
}
METRICS = ("macro_f1", "micro_f1", "macro_auroc", "macro_auprc", "loss")
SUMMARY_COLUMNS = (
    "model",
    "source_dataset",
    "target_dataset",
    "status",
    *METRICS,
    "checkpoint",
    "json_path",
)


@dataclass(frozen=True)
class Evaluation:
    index: int
    model: str
    source_dataset: str
    target_dataset: str
    checkpoint: Path


def evaluation_plan() -> list[Evaluation]:
    """Return exactly the 30 approved external source-to-target evaluations."""
    plan: list[Evaluation] = []
    for model in MODELS:
        for source_dataset in DATASETS:
            for target_dataset in DATASETS:
                if source_dataset == target_dataset:
                    continue
                plan.append(
                    Evaluation(
                        index=len(plan),
                        model=model,
                        source_dataset=source_dataset,
                        target_dataset=target_dataset,
                        checkpoint=CHECKPOINTS[model][source_dataset],
                    )
                )
    return plan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ecg_3_datasets.yaml")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default=None, help="Device override, e.g. cpu or cuda.")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--task-index",
        type=int,
        help="Run one zero-based plan index (0-29), suitable for a Slurm array.",
    )
    group.add_argument(
        "--summarize-only",
        action="store_true",
        help="Do not evaluate; rebuild the 30-row combined CSV from result JSON files.",
    )
    group.add_argument(
        "--list-plan",
        action="store_true",
        help="Print the indexed 30-evaluation plan without evaluating.",
    )
    return parser.parse_args()


def resolved_project_path(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def validate_output_root(output_root: Path) -> Path:
    resolved = resolved_project_path(output_root)
    legacy = resolved_project_path(LEGACY_OUTPUT_ROOT)
    if resolved == legacy or resolved.is_relative_to(legacy):
        raise ValueError(
            "Phase 3 extension output must not be inside the existing "
            f"GRU/Mamba result directory: {legacy}"
        )
    return resolved


def result_path(output_root: Path, evaluation: Evaluation) -> Path:
    model_directory = (
        output_root / "resnet1d"
        if evaluation.model == "resnet1d"
        else output_root / "hybrids" / evaluation.model
    )
    return model_directory / (
        f"{evaluation.model}_{evaluation.source_dataset}_to_"
        f"{evaluation.target_dataset}.json"
    )


def _same_path(left: object, right: Path) -> bool:
    if not isinstance(left, str) or not left:
        return False
    return resolved_project_path(Path(left)) == resolved_project_path(right)


def valid_result(path: Path, evaluation: Evaluation) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(result, dict) or result.get("status") == "failed":
        return None
    if (
        result.get("model") != evaluation.model
        or result.get("dataset") != evaluation.target_dataset
        or result.get("split") != "test"
        or not _same_path(result.get("checkpoint"), evaluation.checkpoint)
    ):
        return None
    for metric in METRICS:
        value = result.get(f"test_{metric}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if not math.isfinite(float(value)):
            return None
    return result


def error_result(evaluation: Evaluation, error: str) -> dict[str, str]:
    return {
        "model": evaluation.model,
        "source_dataset": evaluation.source_dataset,
        "dataset": evaluation.target_dataset,
        "split": "test",
        "checkpoint": str(evaluation.checkpoint),
        "status": "failed",
        "error": error,
    }


def run_evaluation(
    evaluation: Evaluation,
    output_root: Path,
    config: str,
    batch_size: int,
    python: str,
    device: str | None,
) -> str:
    path = result_path(output_root, evaluation)
    if valid_result(path, evaluation) is not None:
        print(f"SKIPPED valid result: {path}", flush=True)
        return "skipped"

    checkpoint = resolved_project_path(evaluation.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing source best checkpoint: {checkpoint}")

    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        python,
        "scripts/evaluate_checkpoint.py",
        "--config",
        config,
        "--model",
        evaluation.model,
        "--dataset",
        evaluation.target_dataset,
        "--checkpoint",
        str(evaluation.checkpoint),
        "--split",
        "test",
        "--batch-size",
        str(batch_size),
        "--output",
        str(path),
    ]
    if device:
        command.extend(("--device", device))

    print(
        f"[{evaluation.index}/29] {evaluation.model} "
        f"{evaluation.source_dataset} -> {evaluation.target_dataset}",
        flush=True,
    )
    print(" ".join(command), flush=True)
    try:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    except Exception as exc:
        path.write_text(
            json.dumps(error_result(evaluation, str(exc)), indent=2), encoding="utf-8"
        )
        raise
    if valid_result(path, evaluation) is None:
        raise ValueError(f"Evaluator did not produce a valid result: {path}")
    return "completed"


def summary_row(
    evaluation: Evaluation, path: Path, result: Mapping[str, Any] | None
) -> dict[str, object]:
    row: dict[str, object] = {
        "model": evaluation.model,
        "source_dataset": evaluation.source_dataset,
        "target_dataset": evaluation.target_dataset,
        "status": "completed" if result is not None else "missing",
        "checkpoint": str(evaluation.checkpoint),
        "json_path": str(path),
    }
    for metric in METRICS:
        row[metric] = result.get(f"test_{metric}", "") if result else ""
    if result is None and path.is_file():
        row["status"] = "invalid_or_failed"
    return row


def write_combined_summary(output_root: Path, plan: Sequence[Evaluation]) -> Path:
    path = output_root / "combined_summary.csv"
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for evaluation in plan:
        json_path = result_path(output_root, evaluation)
        rows.append(summary_row(evaluation, json_path, valid_result(json_path, evaluation)))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote 30-row summary: {path}", flush=True)
    return path


def main() -> int:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    output_root = validate_output_root(Path(args.output_root))
    plan = evaluation_plan()

    if args.list_plan:
        for evaluation in plan:
            print(
                f"{evaluation.index:02d} {evaluation.model} "
                f"{evaluation.source_dataset} -> {evaluation.target_dataset} "
                f"[{evaluation.checkpoint}]"
            )
        return 0
    if args.summarize_only:
        write_combined_summary(output_root, plan)
        return 0

    selected = plan
    if args.task_index is not None:
        if not 0 <= args.task_index < len(plan):
            raise ValueError(f"--task-index must be between 0 and {len(plan) - 1}")
        selected = [plan[args.task_index]]

    failed = False
    for evaluation in selected:
        try:
            run_evaluation(
                evaluation,
                output_root,
                args.config,
                args.batch_size,
                args.python,
                args.device,
            )
        except Exception as exc:
            failed = True
            print(f"FAILED: {exc}", file=sys.stderr, flush=True)

    # Array tasks write unique JSON files. Aggregate once after the array to avoid
    # concurrent writes to the shared CSV.
    if args.task_index is None:
        write_combined_summary(output_root, plan)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
