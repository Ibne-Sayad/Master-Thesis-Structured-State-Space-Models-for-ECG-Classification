"""Run the single controlled PTB-XL GRU balanced-sampling experiment."""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.ecg_3_datasets import ECG3Datasets
from src.training.train import build_model, device_from_config, evaluate, train_one_epoch


EXPECTED_EXPERIMENT = {"dataset": "ptbxl", "model": "gru", "seed": 42}
REQUIRED_METRICS = {"macro_f1", "micro_f1", "macro_auroc", "macro_auprc", "loss"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the single PTB-XL GRU multilabel balanced-sampling experiment."
    )
    parser.add_argument("--config", default="configs/balanced_class_ptbxl_gru.yaml")
    parser.add_argument(
        "--resume", action="store_true", help="Resume from last.pt in the isolated output directory."
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    validate_config(config)
    return config


def validate_config(config: Mapping[str, Any]) -> None:
    experiment = config.get("experiment", {})
    actual = {key: experiment.get(key) for key in EXPECTED_EXPERIMENT}
    if actual != EXPECTED_EXPERIMENT:
        raise ValueError(f"This controlled experiment must be {EXPECTED_EXPERIMENT}, got {actual}")
    if Path(experiment.get("output_dir", "")) != Path("runs/balanced_class/ptbxl/gru"):
        raise ValueError("Balanced output must remain isolated at runs/balanced_class/ptbxl/gru")
    baseline = Path(experiment.get("baseline_result", ""))
    if baseline == Path(experiment["output_dir"]) or baseline in Path(experiment["output_dir"]).parents:
        raise ValueError("Baseline result and balanced output paths must be distinct")

    training = config.get("training", {})
    expected_training = {
        "batch_size": 32,
        "epochs": 20,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "threshold": 0.5,
        "checkpoint_metric": "macro_auroc",
    }
    for key, expected in expected_training.items():
        if training.get(key) != expected:
            raise ValueError(f"training.{key} must remain {expected!r}")

    expected_gru = {
        "hidden_size": 128,
        "num_layers": 2,
        "dropout": 0.2,
        "bidirectional": True,
    }
    if config.get("models", {}).get("gru") != expected_gru:
        raise ValueError("GRU configuration must exactly match runs/phase2/ptbxl/gru")

    balancing = config.get("balancing", {})
    expected_balancing = {
        "sampler": "weighted_random",
        "replacement": True,
        "samples_per_epoch": "train_size",
        "class_rarity": "inverse_positive_prevalence",
        "sample_aggregation": "mean_positive_rarity",
        "zero_positive_weight": "minimum_class_rarity",
        "clip": "median_multiple",
        "clip_multiple": 3.0,
        "normalize_mean": 1.0,
    }
    if balancing != expected_balancing:
        raise ValueError("Balancing configuration differs from the approved controlled intervention")


def label_matrix(dataset: ECG3Datasets, labels: list[str]) -> np.ndarray:
    matrix = dataset.manifest[labels].to_numpy(dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(labels):
        raise ValueError(f"Malformed label matrix shape: {matrix.shape}")
    if not np.isin(matrix, [0.0, 1.0]).all():
        raise ValueError("Labels must be binary multi-hot vectors")
    return matrix


def compute_sample_weights(
    targets: np.ndarray, clip_multiple: float = 3.0
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute capped mean inverse-prevalence weights without breaking co-occurrences."""
    targets = np.asarray(targets, dtype=np.float64)
    if targets.ndim != 2 or targets.shape[0] == 0:
        raise ValueError("targets must be a non-empty [records, classes] matrix")
    if not np.isin(targets, [0.0, 1.0]).all():
        raise ValueError("targets contains malformed non-binary label vectors")
    if clip_multiple <= 0:
        raise ValueError("clip_multiple must be positive")

    counts = targets.sum(axis=0)
    if np.any(counts <= 0):
        raise ValueError("Every configured class must have a positive train example")
    class_rarity = targets.shape[0] / counts
    fallback = float(class_rarity.min())
    raw = np.empty(targets.shape[0], dtype=np.float64)
    for index, row in enumerate(targets):
        positive = row.astype(bool)
        raw[index] = float(class_rarity[positive].mean()) if positive.any() else fallback

    median = float(np.median(raw))
    cap = clip_multiple * median
    clipped = np.minimum(raw, cap)
    weights = clipped / clipped.mean()
    expected_prevalence = (weights[:, None] * targets).sum(axis=0) / weights.sum()
    expected_counts = expected_prevalence * targets.shape[0]
    details = {
        "class_counts": counts.astype(int).tolist(),
        "class_prevalence": (counts / targets.shape[0]).tolist(),
        "inverse_prevalence_class_rarity": class_rarity.tolist(),
        "zero_positive_raw_weight": fallback,
        "raw_weight_median": median,
        "raw_weight_cap": cap,
        "normalized_weight_min": float(weights.min()),
        "normalized_weight_max": float(weights.max()),
        "normalized_weight_mean": float(weights.mean()),
        "expected_sampled_counts_per_epoch": expected_counts.tolist(),
        "expected_sampled_prevalence": expected_prevalence.tolist(),
    }
    return weights, details


def sampled_indices(weights: np.ndarray, seed: int, epoch: int) -> list[int]:
    generator = torch.Generator().manual_seed(int(seed) + int(epoch))
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
        generator=generator,
    )
    return list(iter(sampler))


def make_train_loader(
    dataset: ECG3Datasets, weights: np.ndarray, config: Mapping[str, Any], epoch: int
) -> DataLoader:
    experiment = config["experiment"]
    training = config["training"]
    generator = torch.Generator().manual_seed(int(experiment["seed"]) + int(epoch))
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(dataset),
        replacement=True,
        generator=generator,
    )
    return DataLoader(
        dataset,
        batch_size=int(training["batch_size"]),
        sampler=sampler,
        shuffle=False,
        num_workers=int(training.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )


def make_natural_loader(dataset: ECG3Datasets, config: Mapping[str, Any]) -> DataLoader:
    training = config["training"]
    return DataLoader(
        dataset,
        batch_size=int(training["batch_size"]),
        shuffle=False,
        num_workers=int(training.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )


def make_datasets(config: Mapping[str, Any]) -> tuple[ECG3Datasets, ECG3Datasets, ECG3Datasets]:
    data = config["data"]
    common = {
        "manifest_path": data["manifest"],
        "dataset": config["experiment"]["dataset"],
        "labels": data["labels"],
        "normalize": data.get("normalize", "zscore"),
        "target_length": int(data["signal_length"]),
        "expected_channels": int(data["channels"]),
    }
    return tuple(ECG3Datasets(split=split, **common) for split in ("train", "val", "test"))


def checkpoint_payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    config: Mapping[str, Any],
    epoch: int,
    best_macro_auroc: float,
    val_metrics: Mapping[str, float],
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": deepcopy(dict(config)),
        "model_name": "gru",
        "experiment_name": config["experiment"]["name"],
        "epoch": int(epoch),
        "best_macro_auroc": float(best_macro_auroc),
        "val_metrics": dict(val_metrics),
        "history": deepcopy(history),
        "random_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }


def restore_checkpoint(
    checkpoint: Mapping[str, Any],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    config: Mapping[str, Any],
) -> tuple[int, float, list[dict[str, Any]]]:
    if checkpoint.get("config") != dict(config):
        raise ValueError("Resume config does not exactly match the configuration stored in last.pt")
    model.load_state_dict(checkpoint["model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    state = checkpoint.get("random_state")
    if not isinstance(state, Mapping):
        raise ValueError("Resume checkpoint is missing random_state")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    return (
        int(checkpoint["epoch"]),
        float(checkpoint["best_macro_auroc"]),
        deepcopy(checkpoint["history"]),
    )


def _torch_load(path: Path, map_location: str | torch.device) -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def write_history(output_dir: Path, history: list[dict[str, Any]]) -> None:
    (output_dir / "history.json").write_text(json.dumps(_json_ready(history), indent=2), encoding="utf-8")
    if history:
        with (output_dir / "history.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)


def build_balance_metadata(
    config: Mapping[str, Any], targets: np.ndarray, details: Mapping[str, Any]
) -> dict[str, Any]:
    labels = list(config["data"]["labels"])
    cooccurrence = targets.T @ targets
    return {
        "experiment": deepcopy(dict(config["experiment"])),
        "train_records": int(targets.shape[0]),
        "labels": labels,
        "class_counts": dict(zip(labels, details["class_counts"])),
        "class_prevalence": dict(zip(labels, details["class_prevalence"])),
        "class_rarity": dict(zip(labels, details["inverse_prevalence_class_rarity"])),
        "cooccurrence_counts": {
            label: dict(zip(labels, cooccurrence[index].astype(int).tolist()))
            for index, label in enumerate(labels)
        },
        "records_by_positive_label_count": {
            str(int(count)): int(frequency)
            for count, frequency in zip(*np.unique(targets.sum(axis=1), return_counts=True))
        },
        "multi_positive_records": int((targets.sum(axis=1) > 1).sum()),
        "sample_weight_formula": (
            "mean(N / positive_count_c for positive labels); records with no positive label use "
            "min_c(N / positive_count_c); cap at 3 * median(raw_sample_weight); normalize mean to 1"
        ),
        "sampler": {
            "type": "torch.utils.data.WeightedRandomSampler",
            "replacement": True,
            "num_samples": int(targets.shape[0]),
            "seed": int(config["experiment"]["seed"]),
            "epoch_seed": "seed + epoch",
        },
        "weight_statistics": {
            key: details[key]
            for key in (
                "zero_positive_raw_weight",
                "raw_weight_median",
                "raw_weight_cap",
                "normalized_weight_min",
                "normalized_weight_max",
                "normalized_weight_mean",
            )
        },
        "expected_sampled_counts_per_epoch": dict(
            zip(labels, details["expected_sampled_counts_per_epoch"])
        ),
        "expected_sampled_prevalence": dict(zip(labels, details["expected_sampled_prevalence"])),
        "validation_sampling": "natural_order_no_replacement",
        "test_sampling": "natural_order_no_replacement",
    }


def run_experiment(config: dict[str, Any], resume: bool = False) -> Path:
    validate_config(config)
    seed = int(config["experiment"]["seed"])
    seed_everything(seed)
    output_dir = Path(config["experiment"]["output_dir"])
    baseline_result = Path(config["experiment"]["baseline_result"])
    if output_dir == baseline_result.parent or output_dir in baseline_result.parents:
        raise ValueError("Refusing to place balanced artifacts in the baseline directory")
    last_path = output_dir / "last.pt"
    if resume:
        if not last_path.is_file():
            raise FileNotFoundError(f"--resume requested but checkpoint is missing: {last_path}")
    elif output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset, val_dataset, test_dataset = make_datasets(config)
    labels = list(config["data"]["labels"])
    targets = label_matrix(train_dataset, labels)
    weights, weight_details = compute_sample_weights(
        targets, float(config["balancing"]["clip_multiple"])
    )
    weight_hash = hashlib.sha256(weights.astype("<f8").tobytes()).hexdigest()
    metadata = build_balance_metadata(config, targets, weight_details)
    metadata["normalized_sample_weights_sha256"] = weight_hash

    config_path = output_dir / "config_used.yaml"
    metadata_path = output_dir / "balance_metadata.json"
    if resume:
        saved_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if saved_config != config:
            raise ValueError("config_used.yaml differs from the requested resume configuration")
        saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if saved_metadata.get("normalized_sample_weights_sha256") != weight_hash:
            raise ValueError("Train labels/sample weights differ from the original run")
    else:
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        metadata_path.write_text(json.dumps(_json_ready(metadata), indent=2), encoding="utf-8")

    training = config["training"]
    device = device_from_config(training.get("device", "auto"))
    model = build_model(config, "gru").to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    completed_epoch = 0
    best_macro_auroc = -float("inf")
    history: list[dict[str, Any]] = []
    if resume:
        checkpoint = _torch_load(last_path, map_location=device)
        completed_epoch, best_macro_auroc, history = restore_checkpoint(
            checkpoint, model, optimizer, config
        )

    val_loader = make_natural_loader(val_dataset, config)
    test_loader = make_natural_loader(test_dataset, config)
    best_path = output_dir / "best.pt"
    sampling_history_path = output_dir / "sampling_history.json"
    sampling_history = (
        json.loads(sampling_history_path.read_text(encoding="utf-8"))
        if resume and sampling_history_path.exists()
        else []
    )
    for epoch in range(completed_epoch + 1, int(training["epochs"]) + 1):
        indices = sampled_indices(weights, seed, epoch)
        sampled_targets = targets[indices]
        sampling_record = {
            "epoch": epoch,
            "num_samples": len(indices),
            "class_counts": dict(zip(labels, sampled_targets.sum(axis=0).astype(int).tolist())),
            "class_prevalence": dict(zip(labels, sampled_targets.mean(axis=0).tolist())),
        }
        train_loader = make_train_loader(train_dataset, weights, config, epoch)
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, criterion, device, float(training["threshold"]))
        if not REQUIRED_METRICS.issubset(val_metrics):
            raise ValueError(f"Evaluation metrics are incompatible: {sorted(val_metrics)}")
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(record)
        sampling_history.append(sampling_record)
        score = float(val_metrics["macro_auroc"])
        improved = not np.isnan(score) and score > best_macro_auroc
        if not best_path.exists() or improved:
            if improved:
                best_macro_auroc = score
            torch.save(
                checkpoint_payload(
                    model, optimizer, config, epoch, best_macro_auroc, val_metrics, history
                ),
                best_path,
            )
        write_history(output_dir, history)
        sampling_history_path.write_text(
            json.dumps(_json_ready(sampling_history), indent=2), encoding="utf-8"
        )
        # Write last.pt last: it is the resume commit marker for all epoch artifacts.
        torch.save(
            checkpoint_payload(
                model, optimizer, config, epoch, best_macro_auroc, val_metrics, history
            ),
            last_path,
        )
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} "
            f"macro_f1={val_metrics['macro_f1']:.4f} "
            f"macro_auroc={val_metrics['macro_auroc']:.4f} "
            f"macro_auprc={val_metrics['macro_auprc']:.4f}"
        )

    best = _torch_load(best_path, map_location=device)
    model.load_state_dict(best["model"], strict=True)
    test_metrics = evaluate(model, test_loader, criterion, device, float(training["threshold"]))
    if not REQUIRED_METRICS.issubset(test_metrics):
        raise ValueError(f"Test metrics are incompatible: {sorted(test_metrics)}")
    baseline_metrics = (
        json.loads(baseline_result.read_text(encoding="utf-8")) if baseline_result.is_file() else None
    )
    result = {
        "model": "gru",
        "dataset": "ptbxl",
        "training_intervention": "multilabel_weighted_random_sampler",
        "best_epoch": int(best["epoch"]),
        **{f"test_{key}": value for key, value in test_metrics.items()},
        "baseline_result_path": str(baseline_result),
        "baseline_metrics": baseline_metrics,
    }
    (output_dir / "test_metrics.json").write_text(
        json.dumps(_json_ready(result), indent=2), encoding="utf-8"
    )
    return output_dir


def main() -> None:
    args = parse_args()
    output_dir = run_experiment(load_config(args.config), resume=args.resume)
    print(f"output_dir={output_dir}")


if __name__ == "__main__":
    main()
