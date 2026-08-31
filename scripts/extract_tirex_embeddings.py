"""Extract resumable frozen-TiRex embeddings for one ECG dataset and split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.ecg_3_datasets import ECG3Datasets
from src.models.tirex_frozen import FrozenTiRexEmbedder
from src.training.tirex_zero_shot import (
    DATASETS,
    SPLITS,
    EmbeddingChunkStore,
    extract_dataset,
    load_config,
    preprocessing_metadata,
)
from src.training.train import device_from_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tirex_zero_shot_classification.yaml")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--model-path", default=None, help="Hugging Face ID or local model.ckpt path.")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--backend", choices=("torch", "cuda"), default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    tirex = config["tirex"]
    embedding = config["embedding"]
    output_root = Path(args.output_root or config["experiment"]["output_root"])
    model_path = args.model_path or tirex.get("local_model_path") or tirex["model_identifier"]
    revision = args.revision if args.revision is not None else tirex.get("revision")
    cache_dir = args.cache_dir if args.cache_dir is not None else tirex.get("cache_dir")
    backend = args.backend or tirex["backend"]
    compile_model = args.compile if args.compile is not None else bool(tirex["compile"])
    batch_size = args.batch_size or int(embedding["batch_size"])
    chunk_size = args.chunk_size or int(embedding["chunk_size"])
    num_workers = args.num_workers if args.num_workers is not None else int(embedding["num_workers"])
    device = device_from_config(args.device)

    with Path(config["data"]["ecg_config"]).open("r", encoding="utf-8") as file:
        ecg_config = yaml.safe_load(file)
    dataset = ECG3Datasets(
        manifest_path=ecg_config["data"]["manifest"],
        split=args.split,
        dataset=args.dataset,
        labels=config["data"]["labels"],
        normalize=config["data"]["normalize"],
        target_length=int(config["data"]["signal_length"]),
        expected_channels=int(config["data"]["channels"]),
        channels_first=True,
    )
    metadata = {
        "dataset": args.dataset,
        "split": args.split,
        "total_samples": len(dataset),
        "model_identifier": tirex["model_identifier"],
        "model_path": str(model_path),
        "revision": revision,
        "backend": backend,
        "data_augmentation": False,
        "embedding_dim": None,
        "preprocessing": preprocessing_metadata(config),
        "manifest": str(ecg_config["data"]["manifest"]),
        "ordering": "manifest_filtered_order_shuffle_false",
        "dtype": "float32",
    }
    directory = output_root / "embeddings" / args.dataset / args.split
    store = EmbeddingChunkStore(directory, metadata, resume=args.resume)
    if store.is_complete:
        result = extract_dataset(
            dataset,
            # The embedder is deliberately not constructed for completed outputs.
            embedder=None,  # type: ignore[arg-type]
            store=store,
            batch_size=batch_size,
            chunk_size=chunk_size,
            num_workers=num_workers,
        )
        print(json.dumps(result, indent=2))
        return

    embedder = FrozenTiRexEmbedder(
        model_path=str(model_path),
        revision=revision,
        cache_dir=cache_dir,
        device=str(device),
        backend=backend,
        batch_size=batch_size,
        compile_model=compile_model,
        data_augmentation=False,
    )
    embedder.assert_frozen()
    result = extract_dataset(
        dataset,
        embedder,
        store,
        batch_size=batch_size,
        chunk_size=chunk_size,
        num_workers=num_workers,
    )
    expected_dim = tirex.get("expected_embedding_dim")
    if expected_dim is not None and int(result["embedding_dim"]) != int(expected_dim):
        raise RuntimeError(
            f"Expected embedding dimension {expected_dim}, got {result['embedding_dim']}"
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
