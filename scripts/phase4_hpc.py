"""Prepare and validate parameterized Phase 4 HPC jobs.

This module keeps scheduler-specific orchestration out of the training pipeline.
It creates a resolved per-run YAML file, validates or creates deterministic split
artifacts, checks checkpoint compatibility, and verifies completed outputs.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Mapping

import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.phase4 import (  # noqa: E402
    LABEL_EFFICIENCY_FRACTIONS,
    _torch_load,
    config_with_checkpoint_architecture,
    experiment_output_dir,
    load_phase4_config,
    load_pretrained_weights,
    make_target_dataset,
    normalize_fraction,
    resolve_project_path,
    save_nested_subset_manifests,
    split_output_dir,
    validate_phase4_config,
)
from src.training.train import build_model  # noqa: E402


SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    subparsers = result.add_subparsers(dest="command", required=True)

    checkpoint = subparsers.add_parser(
        "resolve-checkpoint", help="Resolve a model/source checkpoint from the registry."
    )
    checkpoint.add_argument("--registry", required=True)
    checkpoint.add_argument("--model", required=True)
    checkpoint.add_argument("--source", required=True)

    output_root = subparsers.add_parser(
        "resolve-output-root", help="Read the Phase 4 output root from a template."
    )
    output_root.add_argument("--config-template", required=True)

    prepare = subparsers.add_parser(
        "prepare", help="Create a runtime config and validate all job inputs."
    )
    add_job_arguments(prepare)
    prepare.add_argument("--runtime-config", required=True)
    prepare.add_argument("--submission-metadata", required=True)

    postflight = subparsers.add_parser(
        "postflight", help="Validate a completed Phase 4 output directory."
    )
    add_job_arguments(postflight)
    postflight.add_argument("--runtime-config", required=True)
    postflight.add_argument("--submission-metadata", required=True)

    return result


def add_job_arguments(target: argparse.ArgumentParser) -> None:
    target.add_argument("--config-template", required=True)
    target.add_argument("--model", required=True)
    target.add_argument("--source", required=True)
    target.add_argument("--target", required=True)
    target.add_argument("--fraction", type=int, required=True)
    target.add_argument("--seed", type=int, required=True)
    target.add_argument("--checkpoint", required=True)


def load_mapping(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        value = yaml.safe_load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def validate_name(name: str, value: str) -> None:
    if not SAFE_NAME.fullmatch(value):
        raise ValueError(
            f"{name} must contain only letters, digits, '.', '_' or '-': {value!r}"
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_lines(values: list[str]) -> str:
    content = "\n".join(sorted(values)).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def atomic_yaml(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as file:
            yaml.safe_dump(dict(value), file, sort_keys=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(dict(value), file, indent=2)
            file.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def resolve_checkpoint(registry_path: Path, model: str, source: str) -> str:
    validate_name("model", model)
    validate_name("source", source)
    registry = load_mapping(registry_path)
    checkpoints = registry.get("checkpoints")
    if not isinstance(checkpoints, Mapping):
        raise ValueError(f"{registry_path} must contain a checkpoints mapping")
    model_checkpoints = checkpoints.get(model)
    if not isinstance(model_checkpoints, Mapping) or source not in model_checkpoints:
        available = sorted(
            f"{registered_model}/{registered_source}"
            for registered_model, sources in checkpoints.items()
            if isinstance(sources, Mapping)
            for registered_source in sources
        )
        raise ValueError(
            f"No checkpoint registered for {model}/{source}. "
            f"Available: {', '.join(available)}"
        )
    value = str(model_checkpoints[source]).strip()
    if not value:
        raise ValueError(f"Registered checkpoint for {model}/{source} is empty")
    return value


def output_root_from_template(template_path: Path) -> str:
    template = load_mapping(template_path)
    phase4 = template.get("phase4")
    if not isinstance(phase4, Mapping):
        raise ValueError(f"{template_path} must contain a phase4 mapping")
    return str(phase4.get("output_root", "runs/phase4"))


def runtime_config(
    template_path: Path,
    model: str,
    source: str,
    target: str,
    fraction: int,
    seed: int,
    checkpoint: str,
) -> dict[str, Any]:
    for name, value in (("model", model), ("source", source), ("target", target)):
        validate_name(name, value)
    if fraction not in LABEL_EFFICIENCY_FRACTIONS:
        allowed = ", ".join(str(value) for value in LABEL_EFFICIENCY_FRACTIONS)
        raise ValueError(f"fraction must be one of {allowed}, got {fraction}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")

    template = load_mapping(template_path)
    phase4 = template.get("phase4")
    if not isinstance(phase4, Mapping):
        raise ValueError(f"{template_path} must contain a phase4 mapping")

    resolved = dict(template)
    resolved["phase4"] = {
        **dict(phase4),
        "mode": "finetune",
        "model": model,
        "source_dataset": source,
        "target_dataset": target,
        "pretrained_checkpoint": checkpoint,
        "target_fraction": fraction,
        "random_seed": seed,
    }
    return resolved


def validate_runtime_values(
    config: Mapping[str, Any],
    *,
    model: str,
    source: str,
    target: str,
    fraction: int,
    seed: int,
    checkpoint: str,
) -> None:
    expected = {
        "mode": "finetune",
        "model": model,
        "source_dataset": source,
        "target_dataset": target,
        "pretrained_checkpoint": checkpoint,
        "target_fraction": fraction,
        "random_seed": seed,
    }
    phase4 = config["phase4"]
    for key, expected_value in expected.items():
        actual = phase4.get(key)
        if key == "target_fraction":
            matches = normalize_fraction(actual) == float(expected_value)
        elif key == "random_seed":
            matches = int(actual) == int(expected_value)
        else:
            matches = actual == expected_value
        if not matches:
            raise ValueError(
                f"Runtime config mismatch for {key}: "
                f"expected {expected_value!r}, got {actual!r}"
            )


def migrate_legacy_metadata(metadata_path: Path) -> dict[str, Any]:
    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)
    if "fraction" in metadata or "subset_size" in metadata:
        metadata.pop("fraction", None)
        metadata.pop("subset_size", None)
        metadata["schema_note"] = (
            "Fraction-neutral metadata shared by all canonical nested subsets."
        )
        atomic_json(metadata_path, metadata)
    return metadata


def validate_split_artifacts(
    config: Mapping[str, Any],
    target_train: Any,
    fraction: int,
) -> tuple[Path, Path, int]:
    directory = split_output_dir(config)
    expected_sizes = {
        value: max(
            1,
            min(
                len(target_train),
                int(math.ceil(len(target_train) * value / 100.0)),
            ),
        )
        for value in LABEL_EFFICIENCY_FRACTIONS
    }

    for available_fraction in LABEL_EFFICIENCY_FRACTIONS:
        path = directory / f"{available_fraction}_percent.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing canonical subset file: {path}")
        with path.open("r", encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        expected_size = expected_sizes[available_fraction]
        if len(rows) != expected_size:
            raise ValueError(
                f"{path} has {len(rows)} rows; expected {expected_size}"
            )
        indices = [int(row["dataset_index"]) for row in rows]
        if len(indices) != len(set(indices)):
            raise ValueError(f"{path} contains duplicate dataset indices")
        for row, index in zip(rows, indices, strict=True):
            if index < 0 or index >= len(target_train):
                raise ValueError(f"{path} contains out-of-range index {index}")
            expected_row = target_train.manifest.iloc[index]
            if row["record_id"] != str(expected_row["record_id"]):
                raise ValueError(
                    f"{path} record/index mismatch at index {index}: "
                    f"{row['record_id']!r} != {expected_row['record_id']!r}"
                )
            if row["patient_id"] != str(expected_row["patient_id"]):
                raise ValueError(
                    f"{path} patient/index mismatch at index {index}: "
                    f"{row['patient_id']!r} != {expected_row['patient_id']!r}"
                )

    metadata_path = directory / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing split metadata: {metadata_path}")
    metadata = migrate_legacy_metadata(metadata_path)
    expected_metadata = {
        "source_dataset": config["phase4"]["source_dataset"],
        "target_dataset": config["phase4"]["target_dataset"],
        "total_training_size": len(target_train),
        "random_seed": int(config["phase4"]["random_seed"]),
        "split": "train",
        "available_subset_sizes": {
            str(value): expected_sizes[value]
            for value in LABEL_EFFICIENCY_FRACTIONS
        },
    }
    for key, expected_value in expected_metadata.items():
        actual = metadata.get(key)
        if actual != expected_value:
            raise ValueError(
                f"Split metadata mismatch for {key}: "
                f"expected {expected_value!r}, got {actual!r}"
            )

    selected_path = directory / f"{fraction}_percent.csv"
    return directory, selected_path, expected_sizes[fraction]


def checkpoint_compatibility(config: Mapping[str, Any], checkpoint_path: Path) -> None:
    checkpoint = _torch_load(checkpoint_path, map_location="cpu")
    resolved = config_with_checkpoint_architecture(
        config, checkpoint, config["phase4"]["model"]
    )
    model = build_model(resolved, config["phase4"]["model"])
    load_pretrained_weights(model, checkpoint)


def prepare_job(args: argparse.Namespace) -> None:
    template_path = resolve_project_path(args.config_template)
    runtime_path = resolve_project_path(args.runtime_config)
    checkpoint_path = resolve_project_path(args.checkpoint)
    submission_path = resolve_project_path(args.submission_metadata)

    generated = runtime_config(
        template_path,
        args.model,
        args.source,
        args.target,
        args.fraction,
        args.seed,
        args.checkpoint,
    )
    atomic_yaml(runtime_path, generated)

    config = load_phase4_config(runtime_path)
    validate_phase4_config(config, cli_mode="finetune")
    validate_runtime_values(
        config,
        model=args.model,
        source=args.source,
        target=args.target,
        fraction=args.fraction,
        seed=args.seed,
        checkpoint=args.checkpoint,
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing pretrained checkpoint: {checkpoint_path}")
    checkpoint_compatibility(config, checkpoint_path)

    target_train = make_target_dataset(config, "train")
    save_nested_subset_manifests(target_train, config)
    split_directory, selected_split, selected_count = validate_split_artifacts(
        config, target_train, args.fraction
    )

    target_val = make_target_dataset(config, "val")
    target_test = make_target_dataset(config, "test")
    manifest_path = resolve_project_path(config["data"]["manifest"])
    output_directory = experiment_output_dir(config)
    metadata = {
        "status": "prepared",
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "source_dataset": args.source,
        "target_dataset": args.target,
        "target_fraction": args.fraction,
        "random_seed": args.seed,
        "checkpoint": args.checkpoint,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "config_template": args.config_template,
        "config_template_sha256": sha256_file(template_path),
        "runtime_config": args.runtime_config,
        "runtime_config_sha256": sha256_file(runtime_path),
        "manifest": str(config["data"]["manifest"]),
        "manifest_sha256": sha256_file(manifest_path),
        "output_directory": str(output_directory),
        "split_directory": str(split_directory),
        "selected_split_file": str(selected_split),
        "selected_split_sha256": sha256_file(selected_split),
        "selected_training_count": selected_count,
        "available_training_count": len(target_train),
        "validation_count": len(target_val),
        "test_count": len(target_test),
        "test_record_ids_sha256": sha256_lines(
            target_test.manifest["record_id"].astype(str).tolist()
        ),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "requested_gpu_gres": os.environ.get("GPU_GRES"),
        "requested_time_limit": os.environ.get("TIME_LIMIT"),
        "hostname": os.environ.get("HOSTNAME"),
        "git_commit": os.environ.get("PHASE4_GIT_COMMIT"),
    }
    atomic_json(submission_path, metadata)

    print("config_ok=true")
    print(f"checkpoint_sha256={metadata['checkpoint_sha256']}")
    print(f"manifest_sha256={metadata['manifest_sha256']}")
    print(f"target_train_size={len(target_train)}")
    print(f"target_subset_size={selected_count}")
    print(f"target_validation_size={len(target_val)}")
    print(f"target_test_size={len(target_test)}")
    print(f"test_record_ids_sha256={metadata['test_record_ids_sha256']}")
    print("subset_split=train")


def postflight_job(args: argparse.Namespace) -> None:
    runtime_path = resolve_project_path(args.runtime_config)
    submission_path = resolve_project_path(args.submission_metadata)
    config = load_phase4_config(runtime_path)
    validate_runtime_values(
        config,
        model=args.model,
        source=args.source,
        target=args.target,
        fraction=args.fraction,
        seed=args.seed,
        checkpoint=args.checkpoint,
    )
    output_directory = experiment_output_dir(config)

    with (output_directory / "history.json").open("r", encoding="utf-8") as file:
        history = json.load(file)
    with (output_directory / "test_metrics.json").open("r", encoding="utf-8") as file:
        metrics = json.load(file)
    best_checkpoint = _torch_load(output_directory / "best.pt", map_location="cpu")

    if not history:
        raise ValueError("Training history is empty")
    best_history = max(history, key=lambda row: row["val_macro_auroc"])
    if int(best_checkpoint["epoch"]) != int(best_history["epoch"]):
        raise ValueError("best.pt does not match maximum validation Macro AUROC")
    if int(metrics["best_epoch"]) != int(best_checkpoint["epoch"]):
        raise ValueError("test_metrics.json best_epoch does not match best.pt")

    expected_metrics = {
        "mode": "finetune",
        "model": args.model,
        "source_dataset": args.source,
        "target_dataset": args.target,
        "target_fraction": float(args.fraction),
        "random_seed": args.seed,
    }
    for key, expected_value in expected_metrics.items():
        if metrics.get(key) != expected_value:
            raise ValueError(
                f"Result mismatch for {key}: "
                f"expected {expected_value!r}, got {metrics.get(key)!r}"
            )
    if resolve_project_path(metrics["pretrained_checkpoint"]).resolve() != (
        resolve_project_path(args.checkpoint).resolve()
    ):
        raise ValueError("Result checkpoint path does not match submitted checkpoint")

    selected_csv = output_directory / "selected_target_train_samples.csv"
    with selected_csv.open("r", encoding="utf-8", newline="") as file:
        selected_rows = list(csv.DictReader(file))
    if len(selected_rows) != int(metrics["selected_train_samples"]):
        raise ValueError("Selected-sample CSV count does not match test metrics")

    with submission_path.open("r", encoding="utf-8") as file:
        submission = json.load(file)
    submission.update(
        {
            "status": "completed",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "completed_epochs": len(history),
            "best_epoch": int(best_checkpoint["epoch"]),
            "test_metrics": {
                key: value
                for key, value in metrics.items()
                if key.startswith("test_")
            },
        }
    )
    atomic_json(submission_path, submission)

    print(f"completed_epochs={len(history)}")
    print(f"best_epoch={best_checkpoint['epoch']}")
    for metric in (
        "test_loss",
        "test_macro_f1",
        "test_micro_f1",
        "test_macro_auroc",
        "test_macro_auprc",
    ):
        print(f"{metric}={metrics[metric]}")


def main() -> None:
    args = parser().parse_args()
    if args.command == "resolve-checkpoint":
        print(
            resolve_checkpoint(
                resolve_project_path(args.registry), args.model, args.source
            )
        )
    elif args.command == "resolve-output-root":
        print(output_root_from_template(resolve_project_path(args.config_template)))
    elif args.command == "prepare":
        prepare_job(args)
    elif args.command == "postflight":
        postflight_job(args)
    else:  # pragma: no cover
        raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    main()
