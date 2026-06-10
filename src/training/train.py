"""Train LSTM or 1D-ResNet baselines on ECG 3 Datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.ecg_3_datasets import ECG3Datasets
from src.models import LSTMClassifier, ResNet1DClassifier
from src.training.metrics import multilabel_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ECG baseline models.")
    parser.add_argument("--config", default="configs/ecg_3_datasets.yaml")
    parser.add_argument("--model", choices=["lstm", "resnet1d"], required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def device_from_config(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def build_model(config: dict, model_name: str) -> nn.Module:
    data_config = config["data"]
    model_config = config["models"][model_name]
    if model_name == "lstm":
        return LSTMClassifier(
            input_channels=data_config["channels"],
            num_classes=data_config["num_classes"],
            **model_config,
        )
    if model_name == "resnet1d":
        return ResNet1DClassifier(
            input_channels=data_config["channels"],
            num_classes=data_config["num_classes"],
            **model_config,
        )
    raise ValueError(f"Unknown model: {model_name}")


def maybe_subset(dataset: ECG3Datasets, max_samples: int | None) -> ECG3Datasets | Subset:
    if max_samples is None:
        return dataset
    return Subset(dataset, range(min(max_samples, len(dataset))))


def make_loader(config: dict, split: str, batch_size: int, shuffle: bool, max_samples: int | None) -> DataLoader:
    dataset = ECG3Datasets(
        manifest_path=config["data"]["manifest"],
        split=split,
        labels=config["data"]["labels"],
        normalize=config["data"].get("normalize", "zscore"),
    )
    dataset_or_subset = maybe_subset(dataset, max_samples)
    return DataLoader(
        dataset_or_subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=config["training"].get("num_workers", 0),
        pin_memory=torch.cuda.is_available(),
    )


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0
    for batch in tqdm(loader, desc="train", leave=False):
        signals = batch["signal"].to(device)
        targets = batch["target"].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(signals)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * signals.size(0)
        total_examples += signals.size(0)
    return total_loss / max(total_examples, 1)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, threshold: float) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    all_logits = []
    all_targets = []
    for batch in tqdm(loader, desc="val", leave=False):
        signals = batch["signal"].to(device)
        targets = batch["target"].to(device)
        logits = model(signals)
        loss = criterion(logits, targets)
        total_loss += loss.item() * signals.size(0)
        total_examples += signals.size(0)
        all_logits.append(logits.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    metrics = multilabel_metrics(targets_np, logits_np, threshold=threshold)
    metrics["loss"] = total_loss / max(total_examples, 1)
    return metrics


def main() -> None:
    args = parse_args()
    with Path(args.config).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    training_config = config["training"]
    epochs = args.epochs or training_config["epochs"]
    batch_size = args.batch_size or training_config["batch_size"]
    device = device_from_config(training_config.get("device", "auto"))
    output_dir = Path(args.output_dir or f"runs/{args.model}")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader = make_loader(config, "train", batch_size, True, args.max_train_samples)
    val_loader = make_loader(config, "val", batch_size, False, args.max_val_samples)

    model = build_model(config, args.model).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config["learning_rate"],
        weight_decay=training_config["weight_decay"],
    )

    best_macro_auroc = -float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, criterion, device, training_config["threshold"])
        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(epoch_record)
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"macro_f1={val_metrics['macro_f1']:.4f} "
            f"macro_auroc={val_metrics['macro_auroc']:.4f} "
            f"macro_auprc={val_metrics['macro_auprc']:.4f}"
        )

        score = val_metrics["macro_auroc"]
        if not np.isnan(score) and score > best_macro_auroc:
            best_macro_auroc = score
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": config,
                    "model_name": args.model,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                },
                output_dir / "best.pt",
            )

        torch.save(
            {
                "model": model.state_dict(),
                "config": config,
                "model_name": args.model,
                "epoch": epoch,
                "val_metrics": val_metrics,
            },
            output_dir / "last.pt",
        )

        with (output_dir / "history.json").open("w", encoding="utf-8") as file:
            json.dump(history, file, indent=2)
        with (output_dir / "history.csv").open("w", encoding="utf-8") as file:
            headers = list(history[0])
            file.write(",".join(headers) + "\n")
            for row in history:
                file.write(",".join(str(row[header]) for header in headers) + "\n")


if __name__ == "__main__":
    main()
