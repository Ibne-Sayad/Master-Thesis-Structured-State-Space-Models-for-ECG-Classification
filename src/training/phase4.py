"""Phase 4 fine-tuning infrastructure for label-efficient transfer experiments."""

from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
import yaml

from src.datasets.ecg_3_datasets import ECG3Datasets
from src.training.train import build_model, device_from_config, evaluate, train_one_epoch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUPPORTED_MODELS = {"gru", "mamba", "resnet1d"}
LABEL_EFFICIENCY_FRACTIONS = (1, 5, 10, 25, 100)
REQUIRED_PHASE4_KEYS = {
    "mode",
    "model",
    "source_dataset",
    "target_dataset",
    "pretrained_checkpoint",
    "target_fraction",
    "random_seed",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune a pretrained GRU, Mamba, or ResNet1D model on a "
            "target-domain subset."
        )
    )
    parser.add_argument("--config", default="configs/phase4_finetune.yaml")
    parser.add_argument(
        "--mode",
        choices=["finetune"],
        default=None,
        help="Optional explicit mode check; Phase 4 currently supports only finetune.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume this experiment from its existing last.pt checkpoint.",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        loaded = yaml.safe_load(file)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return loaded


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_phase4_config(path: Path) -> dict[str, Any]:
    phase4_file = load_yaml(path)
    base_config_value = phase4_file.get("base_config")
    if not base_config_value:
        raise ValueError("Phase 4 config must define base_config")

    base_config = load_yaml(resolve_project_path(base_config_value))
    phase4_config = phase4_file.get("phase4")
    if not isinstance(phase4_config, dict):
        raise ValueError("Phase 4 config must contain a phase4 mapping")

    missing = sorted(REQUIRED_PHASE4_KEYS - set(phase4_config))
    if missing:
        raise ValueError(f"Missing Phase 4 configuration keys: {', '.join(missing)}")

    config = deepcopy(base_config)
    config["base_config"] = str(base_config_value)
    config["phase4"] = deepcopy(phase4_config)
    return config


def validate_phase4_config(config: Mapping[str, Any], cli_mode: str | None = None) -> None:
    phase4 = config["phase4"]
    mode = cli_mode or phase4["mode"]
    if mode != "finetune":
        raise ValueError(f"Unsupported Phase 4 mode: {mode!r}; expected 'finetune'")
    if cli_mode is not None and phase4["mode"] != cli_mode:
        raise ValueError(
            f"CLI mode {cli_mode!r} does not match config mode {phase4['mode']!r}"
        )
    if phase4["model"] not in SUPPORTED_MODELS:
        raise ValueError(
            f"Phase 4 supports only {', '.join(sorted(SUPPORTED_MODELS))}, "
            f"got {phase4['model']!r}"
        )
    target_fraction = normalize_fraction(phase4["target_fraction"])
    if target_fraction not in LABEL_EFFICIENCY_FRACTIONS:
        allowed = ", ".join(str(value) for value in LABEL_EFFICIENCY_FRACTIONS)
        raise ValueError(
            f"target_fraction must be one of the label-efficiency percentages "
            f"({allowed}), got {phase4['target_fraction']!r}"
        )
    if not str(phase4["source_dataset"]).strip():
        raise ValueError("source_dataset must not be empty")
    if not str(phase4["target_dataset"]).strip():
        raise ValueError("target_dataset must not be empty")
    if not str(phase4["pretrained_checkpoint"]).strip():
        raise ValueError("pretrained_checkpoint must not be empty")


def normalize_fraction(value: float | int) -> float:
    """Return a target percentage in the inclusive range (0, 100]."""
    fraction = float(value)
    if not math.isfinite(fraction) or fraction <= 0.0 or fraction > 100.0:
        raise ValueError(f"target_fraction must be in (0, 100], got {value!r}")
    return fraction


def fraction_token(value: float | int) -> str:
    fraction = normalize_fraction(value)
    if fraction.is_integer():
        return str(int(fraction))
    return f"{fraction:g}".replace(".", "p")


def experiment_output_dir(config: Mapping[str, Any]) -> Path:
    phase4 = config["phase4"]
    root = resolve_project_path(phase4.get("output_root", "runs/phase4"))
    transfer = f"{phase4['source_dataset']}_to_{phase4['target_dataset']}"
    return (
        root
        / transfer
        / phase4["model"]
        / f"frac_{fraction_token(phase4['target_fraction'])}"
        / f"seed_{int(phase4['random_seed'])}"
    )


def split_output_dir(config: Mapping[str, Any]) -> Path:
    phase4 = config["phase4"]
    root = resolve_project_path(phase4.get("output_root", "runs/phase4"))
    transfer = f"{phase4['source_dataset']}_to_{phase4['target_dataset']}"
    return root / "splits" / transfer / f"seed_{int(phase4['random_seed'])}"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def target_master_permutation(dataset_size: int, random_seed: int) -> list[int]:
    """Create the single seeded ordering used by every label-efficiency subset."""
    if dataset_size <= 0:
        raise ValueError("Cannot sample from an empty target training dataset")
    generator = np.random.default_rng(int(random_seed))
    return [int(index) for index in generator.permutation(dataset_size)]


def subset_size(dataset_size: int, target_fraction: float | int) -> int:
    if dataset_size <= 0:
        raise ValueError("Cannot sample from an empty target training dataset")
    percentage = normalize_fraction(target_fraction)
    return min(dataset_size, max(1, math.ceil(dataset_size * percentage / 100.0)))


def nested_target_indices(
    dataset_size: int,
    random_seed: int,
) -> dict[int, list[int]]:
    """Return canonical nested subsets as prefixes of one master permutation."""
    ordering = target_master_permutation(dataset_size, random_seed)
    return {
        fraction: ordering[: subset_size(dataset_size, fraction)]
        for fraction in LABEL_EFFICIENCY_FRACTIONS
    }


def select_target_indices(
    dataset_size: int,
    target_fraction: float | int,
    random_seed: int,
) -> list[int]:
    """Select an ordered prefix of the target-train master permutation."""
    ordering = target_master_permutation(dataset_size, random_seed)
    return ordering[: subset_size(dataset_size, target_fraction)]


def save_subset_manifest(
    dataset: ECG3Datasets,
    selected_indices: list[int],
    path: Path,
    target_fraction: float | int,
    random_seed: int,
) -> None:
    """Persist both filtered-dataset indices and stable record identifiers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "subset_position",
        "target_train_index",
        "record_id",
        "patient_id",
        "dataset",
        "tar_member",
        "target_fraction_percent",
        "random_seed",
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for subset_position, index in enumerate(selected_indices):
            row = dataset.manifest.iloc[index]
            writer.writerow(
                {
                    "subset_position": subset_position,
                    "target_train_index": index,
                    "record_id": row["record_id"],
                    "patient_id": row["patient_id"],
                    "dataset": row["dataset"],
                    "tar_member": row["tar_member"],
                    "target_fraction_percent": normalize_fraction(target_fraction),
                    "random_seed": int(random_seed),
                }
            )


def save_nested_subset_csv(
    dataset: ECG3Datasets,
    selected_indices: list[int],
    path: Path,
) -> None:
    """Write one ordered prefix with identifiers, filtered index, and labels."""
    fields = [
        "record_id",
        "patient_id",
        "dataset_index",
        "label_vector",
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for index in selected_indices:
            row = dataset.manifest.iloc[index]
            label_vector = row[dataset.labels].to_numpy(dtype=np.int64).tolist()
            writer.writerow(
                {
                    "record_id": row["record_id"],
                    "patient_id": row["patient_id"] if "patient_id" in row else "",
                    "dataset_index": index,
                    "label_vector": json.dumps(label_vector, separators=(",", ":")),
                }
            )


def save_nested_subset_manifests(
    dataset: ECG3Datasets,
    config: Mapping[str, Any],
) -> dict[int, list[int]]:
    """Persist canonical target-train subsets once and reuse them across fractions."""
    phase4 = config["phase4"]
    seed = int(phase4["random_seed"])
    subsets = nested_target_indices(len(dataset), seed)
    directory = split_output_dir(config)
    directory.mkdir(parents=True, exist_ok=True)

    subset_paths = {
        fraction: directory / f"{fraction}_percent.csv"
        for fraction in LABEL_EFFICIENCY_FRACTIONS
    }
    metadata_path = directory / "metadata.json"
    existing_paths = [
        path for path in (*subset_paths.values(), metadata_path) if path.exists()
    ]
    if existing_paths:
        missing_paths = [
            path for path in (*subset_paths.values(), metadata_path) if not path.exists()
        ]
        if missing_paths:
            missing = ", ".join(str(path) for path in missing_paths)
            raise FileNotFoundError(
                "Phase 4 split directory is incomplete; refusing to overwrite "
                f"partial provenance. Missing: {missing}"
            )
        return subsets

    for fraction, indices in subsets.items():
        save_nested_subset_csv(
            dataset,
            indices,
            subset_paths[fraction],
        )

    metadata = {
        "source_dataset": phase4["source_dataset"],
        "target_dataset": phase4["target_dataset"],
        "total_training_size": len(dataset),
        "random_seed": seed,
        "creation_timestamp": datetime.now(timezone.utc).isoformat(),
        "split": "train",
        "available_subset_sizes": {
            str(fraction): len(indices) for fraction, indices in subsets.items()
        },
    }
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    return subsets


def _torch_load(path: Path, map_location: str | torch.device) -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def checkpoint_state_dict(checkpoint: Any) -> Mapping[str, torch.Tensor]:
    if isinstance(checkpoint, Mapping):
        for key in ("model", "model_state_dict", "state_dict"):
            candidate = checkpoint.get(key)
            if isinstance(candidate, Mapping):
                return candidate
        if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
            return checkpoint
    raise ValueError(
        "Checkpoint does not contain model weights under 'model', "
        "'model_state_dict', or 'state_dict'"
    )


def remove_data_parallel_prefix(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    if state_dict and all(key.startswith("module.") for key in state_dict):
        return {key.removeprefix("module."): value for key, value in state_dict.items()}
    return dict(state_dict)


def config_with_checkpoint_architecture(
    config: Mapping[str, Any],
    checkpoint: Any,
    model_name: str,
) -> dict[str, Any]:
    """Use checkpoint architecture metadata while retaining Phase 4 data/training settings."""
    resolved = deepcopy(dict(config))
    if not isinstance(checkpoint, Mapping):
        return resolved

    checkpoint_model = checkpoint.get("model_name")
    if checkpoint_model is not None and checkpoint_model != model_name:
        raise ValueError(
            f"Checkpoint model is {checkpoint_model!r}, but Phase 4 requested {model_name!r}"
        )

    checkpoint_config = checkpoint.get("config")
    if isinstance(checkpoint_config, Mapping):
        checkpoint_models = checkpoint_config.get("models")
        if isinstance(checkpoint_models, Mapping) and model_name in checkpoint_models:
            resolved["models"][model_name] = deepcopy(checkpoint_models[model_name])
    return resolved


def load_pretrained_weights(
    model: nn.Module,
    checkpoint: Any,
) -> None:
    """Restore model weights strictly; optimizer state is intentionally ignored."""
    state_dict = remove_data_parallel_prefix(checkpoint_state_dict(checkpoint))
    model.load_state_dict(state_dict, strict=True)


def make_target_dataset(config: Mapping[str, Any], split: str) -> ECG3Datasets:
    data = config["data"]
    return ECG3Datasets(
        manifest_path=resolve_project_path(data["manifest"]),
        split=split,
        dataset=config["phase4"]["target_dataset"],
        labels=data["labels"],
        normalize=data.get("normalize", "zscore"),
        target_length=data["signal_length"],
        expected_channels=data["channels"],
    )


def make_loader(
    dataset: ECG3Datasets | Subset,
    config: Mapping[str, Any],
    shuffle: bool,
    generator: torch.Generator | None = None,
) -> DataLoader:
    training = config["training"]
    return DataLoader(
        dataset,
        batch_size=int(training["batch_size"]),
        shuffle=shuffle,
        num_workers=int(training.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )


def write_history(history: list[dict[str, Any]], output_dir: Path) -> None:
    with (output_dir / "history.json").open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)
    if not history:
        return
    headers = list(history[0])
    for filename in ("history.csv", "train_history.csv"):
        with (output_dir / filename).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=headers)
            writer.writeheader()
            writer.writerows(history)


def load_resume_history(output_dir: Path, completed_epoch: int) -> list[dict[str, Any]]:
    """Load and validate history without discarding any completed epochs."""
    history_path = output_dir / "history.json"
    if not history_path.exists():
        raise FileNotFoundError(
            f"Resume checkpoint reached epoch {completed_epoch}, but history is missing: "
            f"{history_path}"
        )
    try:
        with history_path.open("r", encoding="utf-8") as file:
            history = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read resume history {history_path}: {error}") from error
    if not isinstance(history, list) or not all(
        isinstance(record, dict) for record in history
    ):
        raise ValueError(f"Resume history must be a list of records: {history_path}")

    expected_epochs = list(range(1, completed_epoch + 1))
    actual_epochs = [record.get("epoch") for record in history]
    if actual_epochs != expected_epochs:
        raise ValueError(
            "Resume history is inconsistent with last.pt: "
            f"expected epochs {expected_epochs}, found {actual_epochs}"
        )

    for filename in ("history.csv", "train_history.csv"):
        path = output_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Resume history file is missing: {path}")
        try:
            with path.open("r", encoding="utf-8", newline="") as file:
                csv_epochs = [int(row["epoch"]) for row in csv.DictReader(file)]
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Could not validate resume history {path}: {error}") from error
        if csv_epochs != expected_epochs:
            raise ValueError(
                f"Resume history {path} is inconsistent with last.pt: "
                f"expected epochs {expected_epochs}, found {csv_epochs}"
            )
    return history


def validate_resume_identity(
    requested_config: Mapping[str, Any],
    checkpoint_config: Mapping[str, Any],
    output_dir: Path,
) -> None:
    """Reject a checkpoint belonging to a different Phase 4 experiment."""
    requested = requested_config.get("phase4")
    saved = checkpoint_config.get("phase4")
    if not isinstance(requested, Mapping) or not isinstance(saved, Mapping):
        raise ValueError("Resume checkpoint does not contain a valid Phase 4 config")

    comparisons = {
        "model": lambda value: str(value),
        "source_dataset": lambda value: str(value),
        "target_dataset": lambda value: str(value),
        "target_fraction": normalize_fraction,
        "random_seed": lambda value: int(value),
        "pretrained_checkpoint": lambda value: resolve_project_path(value).resolve(),
    }
    for key, normalize in comparisons.items():
        try:
            requested_value = normalize(requested[key])
            saved_value = normalize(saved[key])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Resume checkpoint has invalid experiment identity field {key!r}"
            ) from error
        if requested_value != saved_value:
            raise ValueError(
                f"Resume checkpoint {key} mismatch: requested {requested_value!r}, "
                f"checkpoint has {saved_value!r}"
            )

    saved_output_dir = experiment_output_dir(checkpoint_config)
    if saved_output_dir.resolve() != output_dir.resolve():
        raise ValueError(
            "Resume checkpoint output directory mismatch: "
            f"expected {output_dir}, checkpoint config resolves to {saved_output_dir}"
        )


def validate_selected_subset(
    path: Path,
    expected_indices: list[int],
    dataset: ECG3Datasets | None = None,
) -> None:
    """Ensure resume reuses the exact target-training subset already recorded."""
    if not path.exists():
        raise FileNotFoundError(f"Resume subset manifest is missing: {path}")
    try:
        with path.open("r", encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        actual_indices = [int(row["target_train_index"]) for row in rows]
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Could not validate resume subset manifest {path}: {error}") from error
    if actual_indices != expected_indices:
        raise ValueError(
            "Resume subset manifest does not match the configured deterministic subset; "
            "refusing to train on different samples"
        )
    if dataset is not None:
        for row, index in zip(rows, expected_indices, strict=True):
            manifest_row = dataset.manifest.iloc[index]
            for field in ("record_id", "patient_id", "dataset", "tar_member"):
                if field in row and str(row[field]) != str(manifest_row[field]):
                    raise ValueError(
                        f"Resume subset manifest {field} mismatch at target index "
                        f"{index}; refusing to train on different samples"
                    )


def _best_macro_auroc(
    best_checkpoint: Any,
    history: list[dict[str, Any]],
    completed_epoch: int,
) -> float:
    if not isinstance(best_checkpoint, Mapping):
        raise ValueError("best.pt is not a checkpoint mapping")
    best_epoch = best_checkpoint.get("epoch")
    if not isinstance(best_epoch, int) or isinstance(best_epoch, bool):
        raise ValueError("best.pt does not contain a valid completed epoch")
    if best_epoch < 1 or best_epoch > completed_epoch:
        raise ValueError(
            f"best.pt epoch {best_epoch!r} is inconsistent with completed epoch "
            f"{completed_epoch}"
        )
    val_metrics = best_checkpoint.get("val_metrics")
    if not isinstance(val_metrics, Mapping) or "macro_auroc" not in val_metrics:
        raise ValueError("best.pt does not contain val_metrics.macro_auroc")
    try:
        best_score = float(val_metrics["macro_auroc"])
        history_scores = [float(record["val_macro_auroc"]) for record in history]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Phase 4 history contains an invalid validation Macro AUROC") from error
    finite_scores = [score for score in history_scores if not np.isnan(score)]
    expected_best = max(finite_scores) if finite_scores else float("nan")
    if not (
        (np.isnan(best_score) and np.isnan(expected_best))
        or math.isclose(best_score, expected_best, rel_tol=1e-12, abs_tol=1e-12)
    ):
        raise ValueError(
            f"best.pt Macro AUROC {best_score} does not match completed history best "
            f"{expected_best}"
        )
    return best_score


def restore_random_state(
    checkpoint: Mapping[str, Any], loader_generator: torch.Generator
) -> bool:
    """Restore RNG state when available; tolerate legacy Phase 4 checkpoints."""
    generator_state = checkpoint.get("loader_generator_state")
    random_state = checkpoint.get("random_state")
    if generator_state is None or not isinstance(random_state, Mapping):
        return False
    try:
        loader_generator.set_state(generator_state)
        random.setstate(random_state["python"])
        np.random.set_state(random_state["numpy"])
        torch.set_rng_state(random_state["torch"])
        cuda_state = random_state.get("cuda")
        if cuda_state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_state)
    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        raise ValueError(f"Could not restore RNG state from last.pt: {error}") from error
    return True


def restore_optimizer_state(
    checkpoint: Mapping[str, Any], optimizer: torch.optim.Optimizer
) -> bool:
    """Restore either current or legacy-named optimizer state when present."""
    optimizer_state = checkpoint.get(
        "optimizer", checkpoint.get("optimizer_state_dict")
    )
    if optimizer_state is None:
        return False
    try:
        optimizer.load_state_dict(optimizer_state)
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError(
            f"Could not restore optimizer state from last.pt: {error}"
        ) from error
    return True


def checkpoint_payload(
    model: nn.Module,
    config: Mapping[str, Any],
    epoch: int,
    val_metrics: Mapping[str, float],
    optimizer: torch.optim.Optimizer | None = None,
    history: list[dict[str, Any]] | None = None,
    loader_generator: torch.Generator | None = None,
) -> dict[str, Any]:
    phase4 = config["phase4"]
    payload = {
        "model": model.state_dict(),
        "config": dict(config),
        "model_name": phase4["model"],
        "experiment_name": experiment_output_dir(config).name,
        "epoch": epoch,
        "val_metrics": dict(val_metrics),
        "mode": "finetune",
        "phase4": deepcopy(phase4),
        "pretrained_checkpoint": str(phase4["pretrained_checkpoint"]),
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if history is not None:
        payload["history"] = deepcopy(history)
    if loader_generator is not None:
        payload["loader_generator_state"] = loader_generator.get_state()
        payload["random_state"] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
    return payload


def run_finetuning(config: dict[str, Any], resume: bool = False) -> Path:
    requested_phase4 = config["phase4"]
    seed = int(requested_phase4["random_seed"])
    seed_everything(seed)

    output_dir = experiment_output_dir(config)
    resume_checkpoint: Any = None
    best_checkpoint: Any = None
    completed_epochs = 0
    history: list[dict[str, Any]] = []
    best_macro_auroc = -float("inf")
    best_path = output_dir / "best.pt"

    if resume:
        resume_path = output_dir / "last.pt"
        print("resume=true")
        print(f"resume_checkpoint={resume_path}")
        if not resume_path.exists():
            raise FileNotFoundError(
                f"--resume was requested, but last.pt does not exist: {resume_path}"
            )
        try:
            resume_checkpoint = _torch_load(resume_path, map_location="cpu")
        except Exception as error:
            raise ValueError(
                f"Could not load resume checkpoint {resume_path}: {error}"
            ) from error
        if not isinstance(resume_checkpoint, Mapping):
            raise ValueError(f"Resume checkpoint is not a mapping: {resume_path}")
        completed_epochs = resume_checkpoint.get("epoch")
        if (
            not isinstance(completed_epochs, int)
            or isinstance(completed_epochs, bool)
            or completed_epochs < 1
        ):
            raise ValueError(
                f"Resume checkpoint has invalid completed epoch: {completed_epochs!r}"
            )
        checkpoint_config = resume_checkpoint.get("config")
        if not isinstance(checkpoint_config, Mapping):
            raise ValueError("Resume checkpoint does not contain its experiment config")
        validate_resume_identity(config, checkpoint_config, output_dir)
        config = deepcopy(dict(checkpoint_config))
        history = load_resume_history(output_dir, completed_epochs)
        if not best_path.exists():
            raise FileNotFoundError(f"Resume best checkpoint is missing: {best_path}")
        try:
            best_checkpoint = _torch_load(best_path, map_location="cpu")
            checkpoint_state_dict(resume_checkpoint)
            checkpoint_state_dict(best_checkpoint)
            best_macro_auroc = _best_macro_auroc(
                best_checkpoint, history, completed_epochs
            )
        except Exception as error:
            raise ValueError(
                f"Could not validate Phase 4 resume checkpoints in {output_dir}: {error}"
            ) from error
        total_epochs = int(config["training"]["epochs"])
        starting_epoch = completed_epochs + 1
        print(f"completed_epochs={completed_epochs}")
        print(f"starting_epoch={starting_epoch}")
        if completed_epochs >= total_epochs:
            print(
                f"resume_complete=true configured_epochs={total_epochs}; "
                "no training required"
            )
            return output_dir
    else:
        print("resume=false")
        checkpoint_path = resolve_project_path(requested_phase4["pretrained_checkpoint"])
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing pretrained checkpoint: {checkpoint_path}")
        try:
            resume_checkpoint = _torch_load(checkpoint_path, map_location="cpu")
        except Exception as error:
            raise ValueError(
                f"Could not load pretrained checkpoint {checkpoint_path}: {error}"
            ) from error
        config = config_with_checkpoint_architecture(
            config, resume_checkpoint, requested_phase4["model"]
        )
        output_dir = experiment_output_dir(config)
        best_path = output_dir / "best.pt"
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "config_used.yaml").open("w", encoding="utf-8") as file:
            yaml.safe_dump(config, file, sort_keys=False)

    phase4 = config["phase4"]
    checkpoint_path = resolve_project_path(phase4["pretrained_checkpoint"])

    target_train = make_target_dataset(config, "train")
    if resume:
        nested_subsets = nested_target_indices(len(target_train), seed)
    else:
        nested_subsets = save_nested_subset_manifests(target_train, config)
    selected_indices = nested_subsets[int(normalize_fraction(phase4["target_fraction"]))]
    subset_manifest_path = output_dir / "selected_target_train_samples.csv"
    if resume:
        validate_selected_subset(subset_manifest_path, selected_indices, target_train)
    else:
        save_subset_manifest(
            target_train,
            selected_indices,
            subset_manifest_path,
            phase4["target_fraction"],
            seed,
        )

    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)
    train_loader = make_loader(
        Subset(target_train, selected_indices),
        config,
        shuffle=True,
        generator=loader_generator,
    )
    val_loader = make_loader(make_target_dataset(config, "val"), config, shuffle=False)
    test_loader = make_loader(make_target_dataset(config, "test"), config, shuffle=False)

    training = config["training"]
    device = device_from_config(training.get("device", "auto"))
    model = build_model(config, phase4["model"]).to(device)
    try:
        load_pretrained_weights(model, resume_checkpoint)
    except (ValueError, RuntimeError) as error:
        checkpoint_kind = "resume" if resume else "pretrained"
        raise ValueError(
            f"Could not restore model from {checkpoint_kind} checkpoint: {error}"
        ) from error
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )

    if resume:
        optimizer_restored = restore_optimizer_state(resume_checkpoint, optimizer)
        random_state_restored = restore_random_state(
            resume_checkpoint, loader_generator
        )
        print(f"optimizer_state_restored={str(optimizer_restored).lower()}")
        if not optimizer_restored:
            print(
                "resume_warning=last.pt has no optimizer state; "
                "using a newly initialized optimizer for backward compatibility"
            )
        print(f"random_state_restored={str(random_state_restored).lower()}")

    for epoch in range(completed_epochs + 1, int(training["epochs"]) + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(
            model, val_loader, criterion, device, float(training["threshold"])
        )
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(record)
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"macro_f1={val_metrics['macro_f1']:.4f} "
            f"macro_auroc={val_metrics['macro_auroc']:.4f} "
            f"macro_auprc={val_metrics['macro_auprc']:.4f}"
        )

        score = val_metrics["macro_auroc"]
        should_save_best = not best_path.exists()
        if not np.isnan(score) and (
            np.isnan(best_macro_auroc) or score > best_macro_auroc
        ):
            best_macro_auroc = score
            should_save_best = True
        payload = checkpoint_payload(
            model,
            config,
            epoch,
            val_metrics,
            optimizer=optimizer,
            history=history,
            loader_generator=loader_generator,
        )
        if should_save_best:
            torch.save(payload, best_path)
        torch.save(payload, output_dir / "last.pt")
        write_history(history, output_dir)

    best_checkpoint = _torch_load(best_path, map_location=device)
    load_pretrained_weights(model, best_checkpoint)
    test_metrics = evaluate(
        model, test_loader, criterion, device, float(training["threshold"])
    )
    result = {
        "mode": "finetune",
        "model": phase4["model"],
        "source_dataset": phase4["source_dataset"],
        "target_dataset": phase4["target_dataset"],
        "target_fraction": normalize_fraction(phase4["target_fraction"]),
        "random_seed": seed,
        "pretrained_checkpoint": str(checkpoint_path),
        "architecture": config["models"][phase4["model"]],
        "selected_train_samples": len(selected_indices),
        "available_target_train_samples": len(target_train),
        "best_epoch": best_checkpoint["epoch"],
        **{f"test_{key}": value for key, value in test_metrics.items()},
    }
    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2))
    return output_dir


def main() -> None:
    args = parse_args()
    config = load_phase4_config(resolve_project_path(args.config))
    validate_phase4_config(config, cli_mode=args.mode)
    output_dir = run_finetuning(config, resume=args.resume)
    print(f"Phase 4 outputs written to {output_dir}")
