"""Evaluate a saved checkpoint on a split without retraining."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.ecg_3_datasets import ECG3Datasets
from src.training.train import build_model, device_from_config, evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained ECG checkpoint without retraining.")
    parser.add_argument("--config", default="configs/ecg_3_datasets.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--device",
        default=None,
        help="Optional device override, for example cpu or cuda.",
    )
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with Path(args.config).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    run_config = checkpoint.get("config", config)

    training_config = run_config["training"]
    batch_size = args.batch_size or training_config["batch_size"]
    device = device_from_config(args.device or training_config.get("device", "auto"))
    checkpoint = torch.load(checkpoint_path, map_location=device)
    run_config = checkpoint.get("config", run_config)
    base_model_name = checkpoint.get("model_name", args.model)

    loader = DataLoader(
        ECG3Datasets(
            manifest_path=run_config["data"]["manifest"],
            split=args.split,
            dataset=args.dataset,
            labels=run_config["data"]["labels"],
            normalize=run_config["data"].get("normalize", "zscore"),
            target_length=run_config["data"].get("signal_length", 1000),
            expected_channels=run_config["data"].get("channels", 12),
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=training_config.get("num_workers", 0),
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model(run_config, base_model_name).to(device)
    model.load_state_dict(checkpoint["model"])

    criterion = nn.BCEWithLogitsLoss()
    metrics = evaluate(model, loader, criterion, device, training_config["threshold"])
    result = {
        "model": base_model_name,
        "experiment_name": checkpoint.get("experiment_name", checkpoint_path.parent.name),
        "dataset": args.dataset,
        "split": args.split,
        "checkpoint": str(checkpoint_path),
        "architecture": run_config["models"][base_model_name],
        "best_epoch": checkpoint.get("epoch"),
        **{f"{args.split}_{key}": value for key, value in metrics.items()},
    }

    output_path = Path(args.output) if args.output else checkpoint_path.parent / f"{args.split}_metrics.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    print(json.dumps(result, indent=2))
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
