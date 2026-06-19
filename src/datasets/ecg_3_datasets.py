"""Tar-based loader for the ECG 3 Datasets package."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import tarfile
from typing import Iterable

import numpy as np
import pandas as pd


LABEL_PREFIX = "diagnostic_superclass__"
ECG_3_LABELS = ["NORM", "MI", "STTC", "CD", "HYP", "OTHER"]
ECG_3_LABEL_COLUMNS = [f"{LABEL_PREFIX}{label}" for label in ECG_3_LABELS]


class ECG3Datasets:
    """PyTorch-compatible dataset that reads signals directly from signals.tar.

    Each item returns a signal shaped ``[channels, time]`` and a multi-hot target
    vector ordered as ``ECG_3_LABEL_COLUMNS`` by default.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        split: str = "train",
        dataset: str | None = None,
        labels: Iterable[str] = ECG_3_LABEL_COLUMNS,
        normalize: str | None = "zscore",
        target_length: int = 1000,
        expected_channels: int = 12,
        channels_first: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Missing manifest: {self.manifest_path}")

        self.manifest = pd.read_csv(self.manifest_path, dtype={"record_id": str, "patient_id": str}, low_memory=False)
        self.manifest = self.manifest[self.manifest["split"] == split].reset_index(drop=True)
        if dataset is not None:
            self.manifest = self.manifest[self.manifest["dataset"] == dataset].reset_index(drop=True)
        if self.manifest.empty:
            dataset_text = f" and dataset {dataset!r}" if dataset is not None else ""
            raise ValueError(f"No rows found for split {split!r}{dataset_text} in {self.manifest_path}")

        self.labels = list(labels)
        missing_labels = [label for label in self.labels if label not in self.manifest.columns]
        if missing_labels:
            raise ValueError(f"Manifest is missing label columns: {missing_labels}")

        self.normalize = normalize
        self.target_length = target_length
        self.expected_channels = expected_channels
        self.channels_first = channels_first
        self._archives: dict[str, tarfile.TarFile] = {}

    def _resolve_path(self, path: str | Path) -> Path:
        path = Path(path)
        if path.is_absolute() and path.exists():
            return path
        if path.exists():
            return path
        for parent in self.manifest_path.resolve().parents:
            candidate = parent / path
            if candidate.exists():
                return candidate
        return path

    def __len__(self) -> int:
        return len(self.manifest)

    def close(self) -> None:
        for archive in self._archives.values():
            archive.close()
        self._archives.clear()

    def _archive(self, tar_path: str) -> tarfile.TarFile:
        tar_path = str(self._resolve_path(tar_path))
        archive = self._archives.get(tar_path)
        if archive is None:
            archive = tarfile.open(tar_path, "r")
            self._archives[tar_path] = archive
        return archive

    def _load_npz_from_tar(self, tar_path: str, tar_member: str) -> tuple[np.ndarray, int]:
        archive = self._archive(tar_path)
        extracted = archive.extractfile(tar_member)
        if extracted is None:
            raise FileNotFoundError(f"Could not read {tar_member!r} from {tar_path!r}")

        with np.load(BytesIO(extracted.read())) as npz:
            signal = npz["signal"].astype(np.float32)
            fs = int(np.asarray(npz["fs"]).item())
        return signal, fs

    def _fix_signal_shape(self, signal: np.ndarray) -> np.ndarray:
        if signal.ndim != 2:
            raise ValueError(f"Expected 2D ECG signal, got shape {signal.shape}")

        if signal.shape[1] == self.expected_channels:
            signal_time_first = signal
        elif signal.shape[0] == self.expected_channels:
            signal_time_first = signal.T
        else:
            raise ValueError(
                f"Expected {self.expected_channels} ECG leads, got shape {signal.shape}"
            )

        length = signal_time_first.shape[0]
        if length > self.target_length:
            start = (length - self.target_length) // 2
            return signal_time_first[start : start + self.target_length]
        if length < self.target_length:
            pad_width = self.target_length - length
            return np.pad(signal_time_first, ((0, pad_width), (0, 0)), mode="constant")
        return signal_time_first

    def __getitem__(self, index: int):
        import torch

        row = self.manifest.iloc[index]
        signal, fs = self._load_npz_from_tar(row["tar_path"], row["tar_member"])
        signal = self._fix_signal_shape(signal)

        if self.normalize == "zscore":
            mean = signal.mean(axis=0, keepdims=True)
            std = signal.std(axis=0, keepdims=True)
            signal = (signal - mean) / np.maximum(std, 1e-6)
        elif self.normalize not in {None, "none"}:
            raise ValueError(f"Unknown normalization mode: {self.normalize!r}")

        if self.channels_first:
            signal = signal.T

        target = row[self.labels].to_numpy(dtype=np.float32)
        return {
            "signal": torch.from_numpy(np.ascontiguousarray(signal)),
            "target": torch.from_numpy(target),
            "fs": fs,
            "record_id": row["record_id"],
            "patient_id": row["patient_id"],
            "dataset": row["dataset"],
        }

    def __del__(self) -> None:
        self.close()
