"""Helpers for CLI-based architecture ablation overrides."""

from __future__ import annotations

import argparse
from copy import deepcopy
from typing import Any


ARCHITECTURE_OVERRIDE_KEYS = {
    "gru": ("hidden_size", "num_layers", "dropout", "bidirectional"),
    "mamba": ("d_model", "num_layers", "d_state", "d_conv", "expand", "dropout"),
}


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "t", "yes", "y"}:
        return True
    if normalized in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")


def add_architecture_override_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--hidden-size", "--hidden_size", dest="hidden_size", type=int, default=None)
    parser.add_argument("--num-layers", "--num_layers", dest="num_layers", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--bidirectional", type=str_to_bool, default=None)
    parser.add_argument("--d-model", "--d_model", dest="d_model", type=int, default=None)
    parser.add_argument("--d-state", "--d_state", dest="d_state", type=int, default=None)
    parser.add_argument("--d-conv", "--d_conv", dest="d_conv", type=int, default=None)
    parser.add_argument("--expand", type=int, default=None)


def architecture_override_values(args: argparse.Namespace) -> dict[str, Any]:
    values = {}
    for key in sorted({key for keys in ARCHITECTURE_OVERRIDE_KEYS.values() for key in keys}):
        value = getattr(args, key, None)
        if value is not None:
            values[key] = value
    return values


def validate_architecture_overrides(model_name: str, overrides: dict[str, Any]) -> None:
    if not overrides:
        return
    supported = set(ARCHITECTURE_OVERRIDE_KEYS.get(model_name, ()))
    if not supported:
        raise ValueError(f"Architecture overrides are only supported for: {', '.join(ARCHITECTURE_OVERRIDE_KEYS)}")
    unsupported = sorted(set(overrides) - supported)
    if unsupported:
        raise ValueError(f"Unsupported architecture override(s) for {model_name}: {', '.join(unsupported)}")


def apply_architecture_overrides(config: dict, model_name: str, overrides: dict[str, Any]) -> dict:
    validate_architecture_overrides(model_name, overrides)
    updated = deepcopy(config)
    updated["models"][model_name].update(overrides)
    return updated


def architecture_experiment_name(model_name: str, model_config: dict, include_suffix: bool) -> str:
    if not include_suffix:
        return model_name
    if model_name == "gru":
        return f"gru_h{model_config['hidden_size']}_l{model_config['num_layers']}"
    if model_name == "mamba":
        return f"mamba_d{model_config['d_model']}_l{model_config['num_layers']}_s{model_config['d_state']}"
    return model_name
