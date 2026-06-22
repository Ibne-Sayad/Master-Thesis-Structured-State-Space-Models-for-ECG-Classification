"""Evaluate Phase 2 checkpoints with validation-tuned multilabel thresholds."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.ecg_3_datasets import ECG3Datasets
from src.training.metrics import multilabel_metrics
from src.training.train import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate checkpoints with validation-tuned thresholds.")
    parser.add_argument("--config", default="configs/ecg_3_datasets.yaml")
    parser.add_argument("--dataset", default="ptbxl")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--run-root", default="runs/phase2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threshold-min", type=float, default=0.05)
    parser.add_argument("--threshold-max", type=float, default=0.95)
    parser.add_argument("--threshold-step", type=float, default=0.05)
    parser.add_argument("--per-class", action="store_true", help="Also tune one threshold per class.")
    parser.add_argument("--output-name", default="test_metrics_tuned.json")
    parser.add_argument("--summary-name", default="threshold_tuning_summary.csv")
    return parser.parse_args()


def make_loader(config: dict, split: str, dataset_name: str, batch_size: int) -> DataLoader:
    dataset = ECG3Datasets(
        manifest_path=config["data"]["manifest"],
        split=split,
        dataset=dataset_name,
        labels=config["data"]["labels"],
        normalize=config["data"].get("normalize", "zscore"),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)


@torch.no_grad()
def collect_logits(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_batches = []
    target_batches = []
    for batch in loader:
        signals = batch["signal"].to(device)
        logits_batches.append(model(signals).cpu().numpy())
        target_batches.append(batch["target"].numpy())
    return np.concatenate(logits_batches, axis=0), np.concatenate(target_batches, axis=0)


def threshold_grid(start: float, stop: float, step: float) -> np.ndarray:
    count = int(round((stop - start) / step)) + 1
    return np.round(np.linspace(start, stop, count), 6)


def tune_global_threshold(y_true: np.ndarray, logits: np.ndarray, grid: np.ndarray) -> tuple[float, float]:
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    best_threshold = float(grid[0])
    best_score = -1.0
    for threshold in grid:
        predictions = (probabilities >= threshold).astype(int)
        score = f1_score(y_true, predictions, average="macro", zero_division=0)
        if score > best_score:
            best_score = float(score)
            best_threshold = float(threshold)
    return best_threshold, best_score


def tune_per_class_thresholds(y_true: np.ndarray, logits: np.ndarray, grid: np.ndarray) -> tuple[list[float], list[float]]:
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    thresholds = []
    scores = []
    for class_index in range(y_true.shape[1]):
        best_threshold = float(grid[0])
        best_score = -1.0
        for threshold in grid:
            predictions = (probabilities[:, class_index] >= threshold).astype(int)
            score = f1_score(y_true[:, class_index], predictions, zero_division=0)
            if score > best_score:
                best_score = float(score)
                best_threshold = float(threshold)
        thresholds.append(best_threshold)
        scores.append(best_score)
    return thresholds, scores


def metrics_with_per_class_thresholds(y_true: np.ndarray, logits: np.ndarray, thresholds: list[float]) -> dict[str, float]:
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    predictions = (probabilities >= np.asarray(thresholds).reshape(1, -1)).astype(int)
    base_metrics = multilabel_metrics(y_true, logits, threshold=0.5)
    return {
        "macro_f1": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, predictions, average="micro", zero_division=0)),
        "macro_auroc": base_metrics["macro_auroc"],
        "macro_auprc": base_metrics["macro_auprc"],
    }


def evaluate_model(
    config: dict,
    model_name: str,
    dataset_name: str,
    run_root: Path,
    batch_size: int,
    grid: np.ndarray,
    include_per_class: bool,
    output_name: str,
) -> dict[str, str | int | float]:
    run_dir = run_root / dataset_name / model_name
    checkpoint_path = run_dir / "best.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    run_config = checkpoint.get("config", config)
    base_model_name = checkpoint.get("model_name", model_name)
    model = build_model(run_config, base_model_name).to(device)
    model.load_state_dict(checkpoint["model"])

    val_loader = make_loader(run_config, "val", dataset_name, batch_size)
    test_loader = make_loader(run_config, "test", dataset_name, batch_size)
    val_logits, val_targets = collect_logits(model, val_loader, device)
    test_logits, test_targets = collect_logits(model, test_loader, device)

    global_threshold, val_global_macro_f1 = tune_global_threshold(val_targets, val_logits, grid)
    default_metrics = multilabel_metrics(test_targets, test_logits, threshold=0.5)
    tuned_metrics = multilabel_metrics(test_targets, test_logits, threshold=global_threshold)

    result = {
        "model": base_model_name,
        "experiment_name": checkpoint.get("experiment_name", run_dir.name),
        "dataset": dataset_name,
        "architecture": run_config["models"][base_model_name],
        "best_epoch": int(checkpoint["epoch"]),
        "default_threshold": 0.5,
        "tuned_global_threshold": global_threshold,
        "val_tuned_global_macro_f1": val_global_macro_f1,
        "test_default_macro_f1": default_metrics["macro_f1"],
        "test_default_micro_f1": default_metrics["micro_f1"],
        "test_default_macro_auroc": default_metrics["macro_auroc"],
        "test_default_macro_auprc": default_metrics["macro_auprc"],
        "test_tuned_global_macro_f1": tuned_metrics["macro_f1"],
        "test_tuned_global_micro_f1": tuned_metrics["micro_f1"],
        "test_tuned_global_macro_auroc": tuned_metrics["macro_auroc"],
        "test_tuned_global_macro_auprc": tuned_metrics["macro_auprc"],
    }

    if include_per_class:
        class_thresholds, val_class_f1 = tune_per_class_thresholds(val_targets, val_logits, grid)
        per_class_metrics = metrics_with_per_class_thresholds(test_targets, test_logits, class_thresholds)
        result.update(
            {
                "tuned_per_class_thresholds": class_thresholds,
                "val_tuned_per_class_f1": val_class_f1,
                "test_tuned_per_class_macro_f1": per_class_metrics["macro_f1"],
                "test_tuned_per_class_micro_f1": per_class_metrics["micro_f1"],
                "test_tuned_per_class_macro_auroc": per_class_metrics["macro_auroc"],
                "test_tuned_per_class_macro_auprc": per_class_metrics["macro_auprc"],
            }
        )

    with (run_dir / output_name).open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    return result


def write_summary(path: Path, rows: list[dict[str, str | int | float]]) -> None:
    headers = [
        "dataset",
        "model",
        "experiment_name",
        "best_epoch",
        "default_threshold",
        "tuned_global_threshold",
        "val_tuned_global_macro_f1",
        "test_default_macro_f1",
        "test_tuned_global_macro_f1",
        "test_default_micro_f1",
        "test_tuned_global_micro_f1",
        "test_default_macro_auroc",
        "test_default_macro_auprc",
    ]
    optional_headers = [
        "test_tuned_per_class_macro_f1",
        "test_tuned_per_class_micro_f1",
    ]
    for header in optional_headers:
        if any(header in row for row in rows):
            headers.append(header)

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    with Path(args.config).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    models = args.models or config.get("phase2", {}).get("models", [])
    grid = threshold_grid(args.threshold_min, args.threshold_max, args.threshold_step)
    run_root = Path(args.run_root)
    rows = []

    for model_name in models:
        row = evaluate_model(
            config=config,
            model_name=model_name,
            dataset_name=args.dataset,
            run_root=run_root,
            batch_size=args.batch_size,
            grid=grid,
            include_per_class=args.per_class,
            output_name=args.output_name,
        )
        rows.append(row)
        print(
            f"{model_name}: default_macro_f1={row['test_default_macro_f1']:.4f} "
            f"tuned_threshold={row['tuned_global_threshold']:.2f} "
            f"tuned_macro_f1={row['test_tuned_global_macro_f1']:.4f} "
            f"auroc={row['test_default_macro_auroc']:.4f} "
            f"auprc={row['test_default_macro_auprc']:.4f}"
        )

    summary_path = run_root / args.dataset / args.summary_name
    write_summary(summary_path, rows)
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
