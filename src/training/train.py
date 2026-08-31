"""Train ECG baseline models on ECG 3 Datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping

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
from src.models import (
    AutoformerClassifier,
    GRUClassifier,
    GRUMambaClassifier,
    LSTMClassifier,
    MambaClassifier,
    MambaGRUClassifier,
    MambaLSTMClassifier,
    MambaResNet1DClassifier,
    PatchTSTClassifier,
    ResNet1DClassifier,
    ResNet1DMambaClassifier,
    ResNet50Classifier,
    RNNClassifier,
)
from src.training.architecture_overrides import (
    add_architecture_override_args,
    apply_architecture_overrides,
    architecture_experiment_name,
    architecture_override_values,
)
from src.training.metrics import multilabel_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ECG baseline models.")
    parser.add_argument("--config", default="configs/ecg_3_datasets.yaml")
    parser.add_argument(
        "--model",
        choices=[
            "autoformer",
            "gru",
            "gru_mamba",
            "lstm",
            "mamba",
            "mamba_gru",
            "mamba_lstm",
            "mamba_resnet1d",
            "patchtst",
            "resnet1d",
            "resnet1d_mamba",
            "resnet50",
            "rnn",
        ],
        required=True,
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--dataset", default=None, help="Optional dataset filter, e.g. ptbxl, cpsc2018, chapman_shaoxing.")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from last.pt in the output directory.",
    )
    parser.add_argument("--skip-test", action="store_true", help="Skip final test evaluation after training.")
    add_architecture_override_args(parser)
    return parser.parse_args()


def device_from_config(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def build_model(config: dict, model_name: str) -> nn.Module:
    data_config = config["data"]
    model_config = config["models"][model_name]
    if model_name == "autoformer":
        return AutoformerClassifier(
            input_channels=data_config["channels"],
            num_classes=data_config["num_classes"],
            **model_config,
        )
    if model_name == "gru":
        return GRUClassifier(
            input_channels=data_config["channels"],
            num_classes=data_config["num_classes"],
            **model_config,
        )
    if model_name == "gru_mamba":
        return GRUMambaClassifier(
            input_channels=data_config["channels"],
            num_classes=data_config["num_classes"],
            **model_config,
        )
    if model_name == "lstm":
        return LSTMClassifier(
            input_channels=data_config["channels"],
            num_classes=data_config["num_classes"],
            **model_config,
        )
    if model_name == "mamba":
        return MambaClassifier(
            input_channels=data_config["channels"],
            num_classes=data_config["num_classes"],
            **model_config,
        )
    if model_name == "mamba_gru":
        return MambaGRUClassifier(
            input_channels=data_config["channels"],
            num_classes=data_config["num_classes"],
            **model_config,
        )
    if model_name == "mamba_lstm":
        return MambaLSTMClassifier(
            input_channels=data_config["channels"],
            num_classes=data_config["num_classes"],
            **model_config,
        )
    if model_name == "mamba_resnet1d":
        return MambaResNet1DClassifier(
            input_channels=data_config["channels"],
            num_classes=data_config["num_classes"],
            **model_config,
        )
    if model_name == "patchtst":
        return PatchTSTClassifier(
            input_channels=data_config["channels"],
            num_classes=data_config["num_classes"],
            signal_length=data_config["signal_length"],
            **model_config,
        )
    if model_name == "resnet1d":
        return ResNet1DClassifier(
            input_channels=data_config["channels"],
            num_classes=data_config["num_classes"],
            **model_config,
        )
    if model_name == "resnet1d_mamba":
        return ResNet1DMambaClassifier(
            input_channels=data_config["channels"],
            num_classes=data_config["num_classes"],
            **model_config,
        )
    if model_name == "resnet50":
        return ResNet50Classifier(
            input_channels=data_config["channels"],
            num_classes=data_config["num_classes"],
            **model_config,
        )
    if model_name == "rnn":
        return RNNClassifier(
            input_channels=data_config["channels"],
            num_classes=data_config["num_classes"],
            **model_config,
        )
    raise ValueError(f"Unknown model: {model_name}")


def maybe_subset(dataset: ECG3Datasets, max_samples: int | None) -> ECG3Datasets | Subset:
    if max_samples is None:
        return dataset
    return Subset(dataset, range(min(max_samples, len(dataset))))


def make_loader(
    config: dict,
    split: str,
    batch_size: int,
    shuffle: bool,
    max_samples: int | None,
    dataset: str | None = None,
) -> DataLoader:
    dataset = ECG3Datasets(
        manifest_path=config["data"]["manifest"],
        split=split,
        dataset=dataset,
        labels=config["data"]["labels"],
        normalize=config["data"].get("normalize", "zscore"),
        target_length=config["data"]["signal_length"],
        expected_channels=config["data"]["channels"],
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


def _torch_load(path: Path, map_location: str | torch.device) -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_resume_state(
    output_dir: Path,
    requested_model: str,
    model: nn.Module,
    device: torch.device,
) -> tuple[int, list[dict[str, Any]], float]:
    """Restore the model and bookkeeping required to continue a Phase 2 run."""
    last_path = output_dir / "last.pt"
    if not last_path.is_file():
        raise FileNotFoundError(
            f"--resume was requested, but last.pt does not exist: {last_path}"
        )
    checkpoint = _torch_load(last_path, map_location=device)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Resume checkpoint is not a mapping: {last_path}")
    checkpoint_model = checkpoint.get("model_name")
    if checkpoint_model != requested_model:
        raise ValueError(
            f"Resume checkpoint model_name {checkpoint_model!r} does not match "
            f"requested model {requested_model!r}"
        )
    completed_epoch = checkpoint.get("epoch")
    if (
        isinstance(completed_epoch, bool)
        or not isinstance(completed_epoch, int)
        or completed_epoch < 1
    ):
        raise ValueError(f"Resume checkpoint has invalid epoch: {completed_epoch!r}")
    try:
        model.load_state_dict(checkpoint["model"], strict=True)
    except KeyError as error:
        raise ValueError("Resume checkpoint is missing model state_dict") from error

    history_path = output_dir / "history.json"
    if not history_path.is_file():
        raise FileNotFoundError(f"Resume history does not exist: {history_path}")
    try:
        history = json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not load resume history {history_path}: {error}") from error
    if not isinstance(history, list) or not history:
        raise ValueError(f"Resume history must be a non-empty list: {history_path}")
    history_epoch = history[-1].get("epoch") if isinstance(history[-1], Mapping) else None
    if history_epoch != completed_epoch:
        raise ValueError(
            f"Resume history ends at epoch {history_epoch!r}, but last.pt is epoch "
            f"{completed_epoch}"
        )

    best_path = output_dir / "best.pt"
    if not best_path.is_file():
        raise FileNotFoundError(f"Resume best checkpoint does not exist: {best_path}")
    best_checkpoint = _torch_load(best_path, map_location=device)
    if not isinstance(best_checkpoint, Mapping):
        raise ValueError(f"Best checkpoint is not a mapping: {best_path}")
    best_model = best_checkpoint.get("model_name")
    if best_model != requested_model:
        raise ValueError(
            f"Best checkpoint model_name {best_model!r} does not match requested "
            f"model {requested_model!r}"
        )
    val_metrics = best_checkpoint.get("val_metrics")
    if not isinstance(val_metrics, Mapping) or "macro_auroc" not in val_metrics:
        raise ValueError("best.pt is missing val_metrics['macro_auroc']")
    try:
        best_macro_auroc = float(val_metrics["macro_auroc"])
    except (TypeError, ValueError) as error:
        raise ValueError("best.pt contains an invalid validation Macro-AUROC") from error
    return completed_epoch + 1, history, best_macro_auroc


def main() -> None:
    args = parse_args()
    with Path(args.config).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    architecture_overrides = architecture_override_values(args)
    config = apply_architecture_overrides(config, args.model, architecture_overrides)
    experiment_name = architecture_experiment_name(
        args.model,
        config["models"][args.model],
        include_suffix=bool(architecture_overrides),
    )

    training_config = config["training"]
    epochs = args.epochs if args.epochs is not None else training_config["epochs"]
    batch_size = args.batch_size if args.batch_size is not None else training_config["batch_size"]
    device = device_from_config(training_config.get("device", "auto"))
    output_dir = Path(args.output_dir or f"runs/{experiment_name}")
    if args.dataset is not None and args.output_dir is None:
        output_dir = Path("runs") / "phase2" / args.dataset / experiment_name
    if args.resume and not (output_dir / "last.pt").is_file():
        raise FileNotFoundError(
            f"--resume was requested, but last.pt does not exist: {output_dir / 'last.pt'}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        with (output_dir / "config_used.yaml").open("w", encoding="utf-8") as file:
            yaml.safe_dump(config, file, sort_keys=False)

    train_loader = make_loader(config, "train", batch_size, True, args.max_train_samples, args.dataset)
    val_loader = make_loader(config, "val", batch_size, False, args.max_val_samples, args.dataset)
    test_loader = None
    if not args.skip_test:
        test_loader = make_loader(config, "test", batch_size, False, args.max_test_samples, args.dataset)

    model = build_model(config, args.model).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config["learning_rate"],
        weight_decay=training_config["weight_decay"],
    )

    best_macro_auroc = -float("inf")
    best_checkpoint_path = output_dir / "best.pt"
    history = []
    start_epoch = 1
    if args.resume:
        start_epoch, history, best_macro_auroc = load_resume_state(
            output_dir, args.model, model, device
        )
        print(
            f"resume=true completed_epoch={start_epoch - 1} "
            f"start_epoch={start_epoch} best_macro_auroc={best_macro_auroc:.6f}"
        )
    for epoch in range(start_epoch, epochs + 1):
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
        should_save_best = not best_checkpoint_path.exists()
        if not np.isnan(score) and score > best_macro_auroc:
            should_save_best = True
            best_macro_auroc = score
        if should_save_best:
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": config,
                    "model_name": args.model,
                    "experiment_name": experiment_name,
                    "architecture_overrides": architecture_overrides,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                },
                best_checkpoint_path,
            )

        torch.save(
            {
                "model": model.state_dict(),
                "config": config,
                "model_name": args.model,
                "experiment_name": experiment_name,
                "architecture_overrides": architecture_overrides,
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
        with (output_dir / "train_history.csv").open("w", encoding="utf-8") as file:
            headers = list(history[0])
            file.write(",".join(headers) + "\n")
            for row in history:
                file.write(",".join(str(row[header]) for header in headers) + "\n")

    if test_loader is not None and best_checkpoint_path.exists():
        checkpoint = _torch_load(best_checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        test_metrics = evaluate(model, test_loader, criterion, device, training_config["threshold"])
        test_record = {
            "model": args.model,
            "experiment_name": experiment_name,
            "dataset": args.dataset or "all",
            "architecture": config["models"][args.model],
            "architecture_overrides": architecture_overrides,
            "best_epoch": checkpoint["epoch"],
            **{f"test_{key}": value for key, value in test_metrics.items()},
        }
        with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as file:
            json.dump(test_record, file, indent=2)
        print(
            f"test_loss={test_metrics['loss']:.4f} "
            f"test_macro_f1={test_metrics['macro_f1']:.4f} "
            f"test_macro_auroc={test_metrics['macro_auroc']:.4f} "
            f"test_macro_auprc={test_metrics['macro_auprc']:.4f}"
        )


if __name__ == "__main__":
    main()
