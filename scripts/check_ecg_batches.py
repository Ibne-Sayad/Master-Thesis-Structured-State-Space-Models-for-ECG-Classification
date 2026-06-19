"""Check ECG dataset item and batch shapes."""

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
    parser = argparse.ArgumentParser(description="Verify fixed ECG item and batch shapes.")
    parser.add_argument("--config", default="configs/ecg_3_datasets.yaml")
    parser.add_argument("--dataset", default="cpsc2018")
    parser.add_argument("--split", default="train")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-batches", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with Path(args.config).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    dataset = ECG3Datasets(
        manifest_path=config["data"]["manifest"],
        split=args.split,
        dataset=args.dataset,
        labels=config["data"]["labels"],
        normalize=config["data"].get("normalize", "zscore"),
        target_length=config["data"]["signal_length"],
        expected_channels=config["data"]["channels"],
    )
    first = dataset[0]
    print(f"items={len(dataset)}")
    print(f"first_signal_shape={tuple(first['signal'].shape)}")
    print(f"first_target_shape={tuple(first['target'].shape)}")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    for batch_index, batch in enumerate(loader, start=1):
        print(
            f"batch={batch_index} "
            f"signal_shape={tuple(batch['signal'].shape)} "
            f"target_shape={tuple(batch['target'].shape)}"
        )
        if batch_index >= args.num_batches:
            break


if __name__ == "__main__":
    main()
