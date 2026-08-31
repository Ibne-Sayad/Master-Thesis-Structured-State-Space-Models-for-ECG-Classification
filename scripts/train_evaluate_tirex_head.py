"""Train one source TiRex linear head and evaluate its two zero-shot targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.tirex_zero_shot import (
    DATASETS,
    evaluate_cross_dataset,
    load_config,
    train_source_head,
)
from src.training.train import device_from_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tirex_zero_shot_classification.yaml")
    parser.add_argument("--source", choices=DATASETS, required=True)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=None, help="Testing override; normally use config value.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    output_root = Path(args.output_root or config["experiment"]["output_root"])
    device = device_from_config(args.device)
    embedding_root = output_root / "embeddings"
    head, checkpoint = train_source_head(
        config=config,
        source=args.source,
        train_dir=embedding_root / args.source / "train",
        val_dir=embedding_root / args.source / "val",
        output_dir=output_root / "heads" / args.source,
        device=device,
        resume=args.resume,
        max_epochs=args.epochs,
    )
    results = []
    if not args.skip_evaluation:
        targets = [
            row["target"] for row in config["directions"] if row["source"] == args.source
        ]
        if len(targets) != 2:
            raise ValueError(f"Expected exactly two targets for {args.source}, got {targets}")
        for target in targets:
            result = evaluate_cross_dataset(
                config=config,
                source=args.source,
                target=target,
                head=head,
                checkpoint=checkpoint,
                target_dir=embedding_root / target / "test",
                output_dir=output_root / "evaluations" / f"{args.source}_to_{target}",
                device=device,
            )
            results.append(result)
    print(json.dumps({"source": args.source, "evaluations": results}, indent=2))


if __name__ == "__main__":
    main()
