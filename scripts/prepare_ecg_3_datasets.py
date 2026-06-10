"""Prepare a manifest for the ECG 3 Datasets package.

The package is expected to contain:

- data/metadata.csv
- data/split_manifest.csv
- data/signals.tar

The ECG signals remain inside signals.tar as compressed .npz files. This script
does not extract them; it creates a manifest that points to each tar member.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tarfile

import pandas as pd


LABEL_PREFIX = "diagnostic_superclass__"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare ECG 3 Datasets manifest.")
    parser.add_argument("--metadata", default="data/metadata.csv")
    parser.add_argument("--splits", default="data/split_manifest.csv")
    parser.add_argument("--signals-tar", default="data/signals.tar")
    parser.add_argument("--output", default="data/processed/ecg_3_datasets/manifest.csv")
    parser.add_argument(
        "--skip-tar-check",
        action="store_true",
        help="Skip validating that tar members referenced by the manifest exist.",
    )
    return parser.parse_args()


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path, dtype={"record_id": str, "patient_id": str}, low_memory=False)


def _tar_members(signals_tar: Path) -> set[str]:
    if not signals_tar.exists():
        raise FileNotFoundError(f"Missing required tar file: {signals_tar}")
    with tarfile.open(signals_tar, "r") as archive:
        return {member.name for member in archive.getmembers() if member.isfile()}


def build_manifest(
    metadata_path: Path,
    split_path: Path,
    signals_tar: Path,
    skip_tar_check: bool = False,
) -> pd.DataFrame:
    metadata = _read_csv(metadata_path)
    splits = _read_csv(split_path)

    required_metadata = {"record_id", "signal_path", "patient_id", "gender", "age"}
    required_splits = {"dataset", "record_id", "patient_id", "split"}

    missing_metadata = required_metadata - set(metadata.columns)
    missing_splits = required_splits - set(splits.columns)
    if missing_metadata:
        raise ValueError(f"metadata.csv is missing columns: {sorted(missing_metadata)}")
    if missing_splits:
        raise ValueError(f"split_manifest.csv is missing columns: {sorted(missing_splits)}")

    label_columns = [column for column in metadata.columns if column.startswith(LABEL_PREFIX)]
    if not label_columns:
        raise ValueError(f"No label columns found with prefix {LABEL_PREFIX!r}")

    manifest = splits.merge(
        metadata,
        on=["record_id", "patient_id"],
        how="left",
        validate="one_to_one",
    )

    if manifest["signal_path"].isna().any():
        missing = manifest.loc[manifest["signal_path"].isna(), "record_id"].head().tolist()
        raise ValueError(f"Some split rows have no metadata match. Examples: {missing}")

    manifest["tar_path"] = signals_tar.as_posix()
    manifest["tar_member"] = "preprocessed/" + manifest["signal_path"].astype(str)

    ordered_columns = [
        "dataset",
        "record_id",
        "patient_id",
        "split",
        "signal_path",
        "tar_path",
        "tar_member",
        "gender",
        "age",
        *label_columns,
    ]
    manifest = manifest[ordered_columns]

    valid_splits = {"train", "val", "test"}
    unknown_splits = sorted(set(manifest["split"]) - valid_splits)
    if unknown_splits:
        raise ValueError(f"Unexpected split names found: {unknown_splits}")

    if not skip_tar_check:
        members = _tar_members(signals_tar)
        missing_members = sorted(set(manifest["tar_member"]) - members)
        if missing_members:
            raise ValueError(f"Tar file is missing {len(missing_members)} members. Example: {missing_members[:5]}")

    return manifest


def main() -> None:
    args = parse_args()
    metadata_path = Path(args.metadata)
    split_path = Path(args.splits)
    signals_tar = Path(args.signals_tar)
    output_path = Path(args.output)

    manifest = build_manifest(
        metadata_path=metadata_path,
        split_path=split_path,
        signals_tar=signals_tar,
        skip_tar_check=args.skip_tar_check,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output_path, index=False)

    label_columns = [column for column in manifest.columns if column.startswith(LABEL_PREFIX)]
    print(f"Wrote {len(manifest):,} rows to {output_path.resolve()}")
    print(f"Splits: {manifest['split'].value_counts().to_dict()}")
    print(f"Datasets: {manifest['dataset'].value_counts().to_dict()}")
    print(f"Labels: {manifest[label_columns].sum().astype(int).to_dict()}")


if __name__ == "__main__":
    main()

