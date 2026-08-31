"""Shared constants and validation helpers for thesis result analysis."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "thesis_results"
TABLES_DIR = OUTPUT_ROOT / "tables"
FIGURES_DIR = OUTPUT_ROOT / "figures"

DATASET_ORDER = ("ptbxl", "cpsc2018", "chapman_shaoxing")
DATASET_NAMES = {
    "ptbxl": "PTB-XL",
    "cpsc2018": "CPSC2018",
    "chapman_shaoxing": "Chapman-Shaoxing",
}

BASE_MODEL_ORDER = ("gru", "mamba", "resnet1d")
HYBRID_MODEL_ORDER = (
    "gru_mamba",
    "mamba_gru",
    "resnet1d_mamba",
    "mamba_resnet1d",
)
IN_DOMAIN_MODEL_ORDER = BASE_MODEL_ORDER + HYBRID_MODEL_ORDER
ZERO_SHOT_MODEL_ORDER = BASE_MODEL_ORDER + ("tirex",)

MODEL_NAMES = {
    "gru": "GRU",
    "mamba": "Mamba",
    "resnet1d": "ResNet1D",
    "gru_mamba": "GRU→Mamba",
    "mamba_gru": "Mamba→GRU",
    "resnet1d_mamba": "ResNet1D→Mamba",
    "mamba_resnet1d": "Mamba→ResNet1D",
    "tirex": "TiRex (frozen)",
    "lstm": "LSTM",
    "patchtst": "PatchTST",
    "rnn": "RNN",
    "autoformer": "Autoformer",
}

MODEL_COLORS = {
    "gru": "#0072B2",
    "mamba": "#D55E00",
    "resnet1d": "#009E73",
    "gru_mamba": "#56B4E9",
    "mamba_gru": "#E69F00",
    "resnet1d_mamba": "#CC79A7",
    "mamba_resnet1d": "#6A3D9A",
    "tirex": "#4D4D4D",
    "standard_gru": "#0072B2",
    "balanced_gru": "#E69F00",
}

METRICS = ("macro_f1", "micro_f1", "macro_auroc", "macro_auprc")
METRIC_NAMES = {
    "macro_f1": "Macro-F1",
    "micro_f1": "Micro-F1",
    "macro_auroc": "Macro-AUROC",
    "macro_auprc": "Macro-AUPRC",
}


def relative_artifact_path(path: Path) -> str:
    """Return a stable repository-relative POSIX path."""
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        document = json.load(file)
    if not isinstance(document, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return document


def metric_values(document: Mapping[str, object], prefix: str = "test_") -> dict[str, float]:
    values: dict[str, float] = {}
    for metric in METRICS:
        key = f"{prefix}{metric}"
        value = document.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Missing numeric {key}")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"Non-finite {key}: {value}")
        values[metric] = value
    return values


def external_directions() -> tuple[tuple[str, str], ...]:
    return tuple(
        (source, target)
        for source in DATASET_ORDER
        for target in DATASET_ORDER
        if source != target
    )


def direction_name(source: str, target: str) -> str:
    return f"{DATASET_NAMES[source]} → {DATASET_NAMES[target]}"


def ensure_output_directories() -> None:
    """Create only the dedicated derived-artifact directories."""
    root = OUTPUT_ROOT.resolve()
    forbidden = tuple((PROJECT_ROOT / name).resolve() for name in ("runs", "results", "data"))
    if any(root == path or root.is_relative_to(path) for path in forbidden):
        raise ValueError(f"Derived output root overlaps raw artifacts: {root}")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def require_unique(rows: Iterable[Mapping[str, object]], columns: tuple[str, ...], label: str) -> None:
    seen: set[tuple[object, ...]] = set()
    for row in rows:
        identity = tuple(row[column] for column in columns)
        if identity in seen:
            raise ValueError(f"Duplicate {label}: {identity}")
        seen.add(identity)
