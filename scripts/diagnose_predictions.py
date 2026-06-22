"""Diagnose thresholded predictions for a trained Phase 2 model."""

from __future__ import annotations

import argparse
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
from src.training.train import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect logits, probabilities, and thresholded labels.")
    parser.add_argument("--config", default="configs/ecg_3_datasets.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with Path(args.config).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(Path(args.run_dir) / "best.pt", map_location=device)
    run_config = checkpoint.get("config", config)
    base_model_name = checkpoint.get("model_name", args.model)
    model = build_model(run_config, base_model_name).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    dataset = ECG3Datasets(
        manifest_path=run_config["data"]["manifest"],
        split=args.split,
        dataset=args.dataset,
        labels=run_config["data"]["labels"],
        normalize=run_config["data"].get("normalize", "zscore"),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    logits_batches = []
    target_batches = []
    with torch.no_grad():
        for batch in loader:
            signals = batch["signal"].to(device)
            logits_batches.append(model(signals).cpu().numpy())
            target_batches.append(batch["target"].numpy())

    logits = np.concatenate(logits_batches, axis=0)
    targets = np.concatenate(target_batches, axis=0)
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    predictions = (probabilities >= args.threshold).astype(int)
    labels = [label.replace("diagnostic_superclass__", "") for label in run_config["data"]["labels"]]

    print(f"samples={len(dataset)}")
    print(f"model={base_model_name}")
    print(f"experiment_name={checkpoint.get('experiment_name', Path(args.run_dir).name)}")
    print(f"dataset={args.dataset}")
    print(f"split={args.split}")
    print(f"best_epoch={checkpoint['epoch']}")
    print(f"threshold={args.threshold}")
    print(f"total_predicted_positives={int(predictions.sum())}")
    print(f"total_true_positives={int(targets.sum())}")
    print()
    print("label,logit_mean,logit_min,logit_max,prob_mean,prob_min,prob_max,predicted_positives,true_positives,f1")
    for class_index, label in enumerate(labels):
        class_f1 = f1_score(targets[:, class_index], predictions[:, class_index], zero_division=0)
        print(
            f"{label},"
            f"{logits[:, class_index].mean():.6f},"
            f"{logits[:, class_index].min():.6f},"
            f"{logits[:, class_index].max():.6f},"
            f"{probabilities[:, class_index].mean():.6f},"
            f"{probabilities[:, class_index].min():.6f},"
            f"{probabilities[:, class_index].max():.6f},"
            f"{int(predictions[:, class_index].sum())},"
            f"{int(targets[:, class_index].sum())},"
            f"{class_f1:.6f}"
        )

    print()
    print("threshold,macro_f1,micro_f1,predicted_positives")
    for threshold in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        thresholded = (probabilities >= threshold).astype(int)
        print(
            f"{threshold:.2f},"
            f"{f1_score(targets, thresholded, average='macro', zero_division=0):.6f},"
            f"{f1_score(targets, thresholded, average='micro', zero_division=0):.6f},"
            f"{int(thresholded.sum())}"
        )


if __name__ == "__main__":
    main()
