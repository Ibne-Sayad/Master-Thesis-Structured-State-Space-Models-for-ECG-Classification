"""Extract penultimate ECG model embeddings from trained checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.train import build_model, device_from_config, make_loader


CLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP", "OTHER"]
SUPPORTED_MODELS = ("gru", "mamba", "resnet1d")
DEFAULT_MODELS = ("mamba", "resnet1d")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract test-split latent embeddings for ECG classifiers.")
    parser.add_argument("--config", default="configs/ecg_3_datasets.yaml")
    parser.add_argument("--dataset", default="ptbxl", choices=["ptbxl", "chapman_shaoxing", "cpsc2018"])
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), choices=SUPPORTED_MODELS)
    parser.add_argument("--checkpoint-root", default="runs/phase2")
    parser.add_argument(
        "--checkpoint-paths",
        nargs="*",
        default=[],
        help="Optional explicit checkpoints as model=path entries.",
    )
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-dir", default="results/embeddings")
    parser.add_argument("--device", default=None, help="Override training.device, e.g. cpu or cuda.")
    return parser.parse_args()


def mamba_features(model: torch.nn.Module, signals: torch.Tensor) -> torch.Tensor:
    """Return the pooled representation before Mamba's dropout/linear classifier."""
    x = signals.transpose(1, 2)
    x = model.input_proj(x)
    x = model.layers(x)
    x = model.norm(x)
    return x.mean(dim=1)


def resnet1d_features(model: torch.nn.Module, signals: torch.Tensor) -> torch.Tensor:
    """Return the pooled representation before ResNet1D's dropout/linear classifier."""
    x = model.stem(signals)
    x = model.stages(x)
    return model.pool(x).squeeze(-1)


def gru_features(model: torch.nn.Module, signals: torch.Tensor) -> torch.Tensor:
    """Return the hidden representation before GRU's classifier."""
    x = signals.transpose(1, 2)
    _, hidden = model.gru(x)
    if model.gru.bidirectional:
        return torch.cat([hidden[-2], hidden[-1]], dim=1)
    return hidden[-1]


def extract_features(model_name: str, model: torch.nn.Module, signals: torch.Tensor) -> torch.Tensor:
    if model_name == "gru":
        return gru_features(model, signals)
    if model_name == "mamba":
        return mamba_features(model, signals)
    if model_name == "resnet1d":
        return resnet1d_features(model, signals)
    raise ValueError(f"Unsupported model for embedding extraction: {model_name}")


@torch.no_grad()
def collect_embeddings(
    model_name: str,
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_embeddings: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_record_ids: list[str] = []
    all_patient_ids: list[str] = []

    for batch in tqdm(loader, desc=f"extract {model_name}", leave=False):
        signals = batch["signal"].to(device)
        embeddings = extract_features(model_name, model, signals)
        all_embeddings.append(embeddings.cpu().numpy())
        all_targets.append(batch["target"].cpu().numpy())
        all_record_ids.extend(str(value) for value in batch["record_id"])
        all_patient_ids.extend(str(value) for value in batch["patient_id"])

    return (
        np.concatenate(all_embeddings, axis=0),
        np.concatenate(all_targets, axis=0),
        np.asarray(all_record_ids),
        np.asarray(all_patient_ids),
    )


def main() -> None:
    args = parse_args()
    with Path(args.config).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    batch_size = args.batch_size or config["training"]["batch_size"]
    device = torch.device(args.device) if args.device else device_from_config(config["training"].get("device", "auto"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_paths = {}
    for item in args.checkpoint_paths:
        if "=" not in item:
            raise ValueError(f"Expected model=path checkpoint entry, got: {item}")
        model_name, checkpoint_path = item.split("=", 1)
        checkpoint_paths[model_name] = Path(checkpoint_path)

    loader = make_loader(
        config=config,
        split=args.split,
        batch_size=batch_size,
        shuffle=False,
        max_samples=args.max_samples,
        dataset=args.dataset,
    )

    for model_name in args.models:
        checkpoint_path = checkpoint_paths.get(
            model_name,
            Path(args.checkpoint_root) / args.dataset / model_name / "best.pt",
        )
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=device)
        run_config = checkpoint.get("config", config)
        model = build_model(run_config, model_name).to(device)
        model.load_state_dict(checkpoint["model"])

        embeddings, targets, record_ids, patient_ids = collect_embeddings(model_name, model, loader, device)
        output_path = output_dir / f"{args.dataset}_{model_name}_{args.split}_embeddings.npz"
        np.savez_compressed(
            output_path,
            embeddings=embeddings,
            targets=targets,
            record_ids=record_ids,
            patient_ids=patient_ids,
            class_names=np.asarray(CLASS_NAMES),
            label_columns=np.asarray(run_config["data"]["labels"]),
            dataset=args.dataset,
            split=args.split,
            model=model_name,
            experiment_name=checkpoint.get("experiment_name", checkpoint_path.parent.name),
            checkpoint=str(checkpoint_path),
            best_epoch=checkpoint.get("epoch", -1),
        )
        print(
            f"wrote {output_path} "
            f"embeddings_shape={embeddings.shape} targets_shape={targets.shape} "
            f"checkpoint={checkpoint_path}"
        )


if __name__ == "__main__":
    main()
