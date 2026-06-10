"""Smoke test the ECG 3 Datasets tar-based loader."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from torch.utils.data import DataLoader
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.ecg_3_datasets import ECG3Datasets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load a small batch from each ECG split.")
    parser.add_argument("--config", default="configs/ecg_3_datasets.yaml")
    parser.add_argument("--batch-size", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with Path(args.config).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    manifest_path = config["data"]["manifest"]
    labels = config["data"]["labels"]
    normalize = config["data"].get("normalize", "zscore")
    batch_size = args.batch_size or config["training"]["batch_size"]

    for split in ["train", "val", "test"]:
        dataset = ECG3Datasets(
            manifest_path=manifest_path,
            split=split,
            labels=labels,
            normalize=normalize,
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        batch = next(iter(loader))
        print(
            f"{split}: rows={len(dataset):,}, "
            f"signal={tuple(batch['signal'].shape)}, "
            f"target={tuple(batch['target'].shape)}, "
            f"fs={batch['fs'][0].item()}"
        )
        dataset.close()


if __name__ == "__main__":
    main()
