"""Reusable infrastructure for frozen-TiRex ECG transfer experiments."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import uuid
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
import yaml

from src.models.tirex_frozen import FrozenTiRexEmbedder, LinearMultilabelHead
from src.training.metrics import multilabel_metrics


DATASETS = ("ptbxl", "cpsc2018", "chapman_shaoxing")
SPLITS = ("train", "val", "test")


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def atomic_torch_save(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("wb") as file:
        torch.save(payload, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    required = {"experiment", "data", "tirex", "embedding", "head", "directions"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"TiRex config is missing sections: {sorted(missing)}")
    validate_directions(config["directions"])
    return config


def validate_directions(directions: list[dict[str, str]]) -> None:
    identities = [(row.get("source"), row.get("target")) for row in directions]
    expected = {(source, target) for source in DATASETS for target in DATASETS if source != target}
    if len(identities) != 6 or len(set(identities)) != 6 or set(identities) != expected:
        raise ValueError("directions must contain exactly the six unique cross-dataset pairs")


def preprocessing_metadata(config: dict[str, Any]) -> dict[str, Any]:
    data = config["data"]
    return {
        "channels": int(data["channels"]),
        "signal_length": int(data["signal_length"]),
        "normalize": data["normalize"],
        "labels": list(data["labels"]),
        "crop": "center",
        "padding": "right_zero",
    }


class EmbeddingChunkStore:
    """Atomic, contiguous chunk storage with strict resume validation."""

    def __init__(
        self,
        directory: str | Path,
        metadata: dict[str, Any],
        *,
        resume: bool,
    ) -> None:
        self.directory = Path(directory)
        self.chunks_dir = self.directory / "chunks"
        self.metadata_path = self.directory / "metadata.json"
        self.complete_path = self.directory / "complete.json"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        self.metadata = metadata
        if self.metadata_path.exists():
            existing = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            comparable = {k: v for k, v in existing.items() if k not in {"embedding_dim"}}
            requested = {k: v for k, v in metadata.items() if k not in {"embedding_dim"}}
            if comparable != requested:
                raise ValueError("Existing embedding metadata does not match this extraction")
            self.metadata = existing
        else:
            atomic_json(self.metadata_path, metadata)

        if self.complete_path.exists():
            self._validate_complete()
        elif self.chunk_paths() and not resume:
            raise FileExistsError(
                f"Partial extraction exists at {self.directory}; rerun with --resume"
            )

    @property
    def is_complete(self) -> bool:
        return self.complete_path.is_file()

    def chunk_paths(self) -> list[Path]:
        return sorted(self.chunks_dir.glob("chunk_*.pt"))

    def scan(self) -> tuple[int, int | None]:
        next_index = 0
        embedding_dim: int | None = self.metadata.get("embedding_dim")
        for expected_number, path in enumerate(self.chunk_paths()):
            if path.name != f"chunk_{expected_number:06d}.pt":
                raise ValueError(f"Non-contiguous chunk numbering at {path}")
            chunk = torch.load(path, map_location="cpu", weights_only=False)
            start, end = int(chunk["start"]), int(chunk["end"])
            embeddings, targets = chunk["embeddings"], chunk["targets"]
            count = end - start
            if start != next_index or count <= 0:
                raise ValueError(f"Non-contiguous sample range in {path}")
            if embeddings.ndim != 2 or embeddings.shape[0] != count:
                raise ValueError(f"Invalid embeddings in {path}")
            if targets.ndim != 2 or targets.shape[0] != count:
                raise ValueError(f"Invalid targets in {path}")
            if len(chunk["record_ids"]) != count or len(chunk["patient_ids"]) != count:
                raise ValueError(f"Invalid identifiers in {path}")
            current_dim = int(embeddings.shape[1])
            if embedding_dim is not None and current_dim != embedding_dim:
                raise ValueError(f"Embedding dimension mismatch in {path}")
            embedding_dim = current_dim
            next_index = end
        return next_index, embedding_dim

    def append(
        self,
        *,
        start: int,
        embeddings: torch.Tensor,
        targets: torch.Tensor,
        record_ids: list[str],
        patient_ids: list[str],
    ) -> Path:
        current, embedding_dim = self.scan()
        if self.is_complete:
            raise FileExistsError("Cannot append to a completed extraction")
        if start != current:
            raise ValueError(f"Expected chunk to start at {current}, got {start}")
        count = int(embeddings.shape[0])
        if count == 0:
            raise ValueError("Cannot write an empty chunk")
        if embeddings.ndim != 2 or targets.ndim != 2 or targets.shape[0] != count:
            raise ValueError("Malformed embedding chunk")
        if len(record_ids) != count or len(patient_ids) != count:
            raise ValueError("Identifier count does not match embedding count")
        actual_dim = int(embeddings.shape[1])
        if embedding_dim is not None and embedding_dim != actual_dim:
            raise ValueError("Embedding dimension changed during extraction")
        chunk_number = len(self.chunk_paths())
        path = self.chunks_dir / f"chunk_{chunk_number:06d}.pt"
        atomic_torch_save(
            path,
            {
                "start": start,
                "end": start + count,
                "embeddings": embeddings.detach().cpu().to(torch.float32).contiguous(),
                "targets": targets.detach().cpu().to(torch.float32).contiguous(),
                "record_ids": [str(value) for value in record_ids],
                "patient_ids": [str(value) for value in patient_ids],
            },
        )
        if self.metadata.get("embedding_dim") is None:
            self.metadata["embedding_dim"] = actual_dim
            atomic_json(self.metadata_path, self.metadata)
        return path

    def mark_complete(self, total_samples: int) -> None:
        next_index, embedding_dim = self.scan()
        if next_index != total_samples:
            raise ValueError(f"Cannot complete {next_index}/{total_samples} samples")
        atomic_json(
            self.complete_path,
            {
                "status": "complete",
                "total_samples": total_samples,
                "embedding_dim": embedding_dim,
                "chunks": len(self.chunk_paths()),
            },
        )

    def _validate_complete(self) -> None:
        payload = json.loads(self.complete_path.read_text(encoding="utf-8"))
        next_index, embedding_dim = self.scan()
        if payload.get("status") != "complete" or int(payload["total_samples"]) != next_index:
            raise ValueError(f"Invalid completion marker in {self.directory}")
        if int(payload["embedding_dim"]) != embedding_dim:
            raise ValueError(f"Completion embedding dimension mismatch in {self.directory}")


def _batch_strings(values: Any) -> list[str]:
    return [str(value) for value in values]


def extract_dataset(
    dataset: Any,
    embedder: FrozenTiRexEmbedder,
    store: EmbeddingChunkStore,
    *,
    batch_size: int,
    chunk_size: int,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Extract remaining samples in deterministic dataset order."""

    if store.is_complete:
        complete = json.loads(store.complete_path.read_text(encoding="utf-8"))
        return {**complete, "status": "already_complete"}
    start, _ = store.scan()
    if start > len(dataset):
        raise ValueError("Stored chunks exceed dataset length")
    subset = Subset(dataset, range(start, len(dataset)))
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    pending_embeddings: list[torch.Tensor] = []
    pending_targets: list[torch.Tensor] = []
    pending_records: list[str] = []
    pending_patients: list[str] = []
    pending_count = 0
    next_index = start

    def flush(take: int) -> None:
        nonlocal pending_embeddings, pending_targets, pending_records
        nonlocal pending_patients, pending_count, next_index
        embeddings = torch.cat(pending_embeddings, dim=0)
        targets = torch.cat(pending_targets, dim=0)
        store.append(
            start=next_index,
            embeddings=embeddings[:take],
            targets=targets[:take],
            record_ids=pending_records[:take],
            patient_ids=pending_patients[:take],
        )
        next_index += take
        embeddings = embeddings[take:]
        targets = targets[take:]
        pending_embeddings = [embeddings] if embeddings.numel() else []
        pending_targets = [targets] if targets.numel() else []
        pending_records = pending_records[take:]
        pending_patients = pending_patients[take:]
        pending_count -= take

    for batch in loader:
        embeddings = embedder(batch["signal"])
        pending_embeddings.append(embeddings)
        pending_targets.append(batch["target"].cpu())
        pending_records.extend(_batch_strings(batch["record_id"]))
        pending_patients.extend(_batch_strings(batch["patient_id"]))
        pending_count += int(embeddings.shape[0])
        while pending_count >= chunk_size:
            flush(chunk_size)
    if pending_count:
        flush(pending_count)
    store.mark_complete(len(dataset))
    return {
        "status": "complete",
        "total_samples": len(dataset),
        "embedding_dim": store.metadata["embedding_dim"],
        "chunks": len(store.chunk_paths()),
    }


def require_complete_embedding(directory: str | Path) -> tuple[dict[str, Any], list[Path]]:
    directory = Path(directory)
    if not (directory / "complete.json").is_file():
        raise FileNotFoundError(f"Embedding extraction is not complete: {directory}")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    store = EmbeddingChunkStore(directory, metadata, resume=True)
    return metadata, store.chunk_paths()


def iter_chunk_batches(
    chunk_paths: Iterable[Path],
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
    paths = list(chunk_paths)
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(paths)
    for path in paths:
        chunk = torch.load(path, map_location="cpu", weights_only=False)
        embeddings = chunk["embeddings"].to(torch.float32)
        targets = chunk["targets"].to(torch.float32)
        if shuffle:
            generator = torch.Generator().manual_seed(seed + int(chunk["start"]))
            indices = torch.randperm(len(embeddings), generator=generator)
        else:
            indices = torch.arange(len(embeddings))
        for offset in range(0, len(indices), batch_size):
            selected = indices[offset : offset + batch_size]
            yield embeddings[selected], targets[selected]


@torch.inference_mode()
def evaluate_head(
    head: LinearMultilabelHead,
    chunk_paths: Iterable[Path],
    *,
    batch_size: int,
    device: torch.device,
    threshold: float,
) -> dict[str, float]:
    head.eval()
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    logits_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    total_loss = 0.0
    total_elements = 0
    for embeddings, targets in iter_chunk_batches(
        chunk_paths, batch_size=batch_size, shuffle=False, seed=0
    ):
        logits = head(embeddings.to(device))
        target_device = targets.to(device)
        total_loss += float(criterion(logits, target_device).item())
        total_elements += int(target_device.numel())
        logits_all.append(logits.cpu().numpy())
        targets_all.append(targets.numpy())
    if not logits_all:
        raise ValueError("No embeddings were available for evaluation")
    metrics = multilabel_metrics(
        np.concatenate(targets_all), np.concatenate(logits_all), threshold=threshold
    )
    metrics["loss"] = total_loss / total_elements
    return metrics


def state_digest(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def train_source_head(
    *,
    config: dict[str, Any],
    source: str,
    train_dir: Path,
    val_dir: Path,
    output_dir: Path,
    device: torch.device,
    resume: bool,
    max_epochs: int | None = None,
) -> tuple[LinearMultilabelHead, dict[str, Any]]:
    train_meta, train_chunks = require_complete_embedding(train_dir)
    val_meta, val_chunks = require_complete_embedding(val_dir)
    if train_meta["dataset"] != source or train_meta["split"] != "train":
        raise ValueError("Source training may access only its own train embeddings")
    if val_meta["dataset"] != source or val_meta["split"] != "val":
        raise ValueError("Source selection may access only its own validation embeddings")
    for key in (
        "model_identifier",
        "model_path",
        "revision",
        "backend",
        "embedding_dim",
        "preprocessing",
    ):
        if train_meta.get(key) != val_meta.get(key):
            raise ValueError(f"Train/validation embedding metadata mismatch: {key}")

    head_config = config["head"]
    epochs = int(max_epochs if max_epochs is not None else head_config["epochs"])
    embedding_dim = int(train_meta["embedding_dim"])
    num_classes = int(head_config["num_classes"])
    seed = int(config["experiment"]["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    head = LinearMultilabelHead(embedding_dim, num_classes).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=float(head_config["learning_rate"]),
        weight_decay=float(head_config["weight_decay"]),
    )
    criterion = nn.BCEWithLogitsLoss()
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path = output_dir / "best.pt", output_dir / "last.pt"
    history_path = output_dir / "history.json"
    history: list[dict[str, Any]] = []
    start_epoch = 1
    best_score = -float("inf")

    if resume and last_path.exists():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        if checkpoint["source_dataset"] != source or int(checkpoint["embedding_dim"]) != embedding_dim:
            raise ValueError("Resume checkpoint identity does not match this source run")
        head.load_state_dict(checkpoint["head_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_score = float(checkpoint["best_macro_auroc"])
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
    elif last_path.exists() or best_path.exists():
        raise FileExistsError(f"Head artifacts exist at {output_dir}; rerun with --resume")

    metadata = {
        "source_dataset": source,
        "model_identifier": train_meta["model_identifier"],
        "model_path": train_meta["model_path"],
        "revision": train_meta.get("revision"),
        "backend": train_meta["backend"],
        "embedding_dim": embedding_dim,
        "preprocessing": train_meta["preprocessing"],
        "seed": seed,
        "head_architecture": {"type": "linear", "in_features": embedding_dim, "out_features": num_classes},
        "training": dict(head_config),
    }
    atomic_json(output_dir / "config.json", metadata)

    for epoch in range(start_epoch, epochs + 1):
        head.train()
        total_loss = 0.0
        total_examples = 0
        for embeddings, targets in iter_chunk_batches(
            train_chunks,
            batch_size=int(head_config["batch_size"]),
            shuffle=True,
            seed=seed + epoch,
        ):
            embeddings, targets = embeddings.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(embeddings)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(embeddings)
            total_examples += len(embeddings)
        val_metrics = evaluate_head(
            head,
            val_chunks,
            batch_size=int(head_config["batch_size"]),
            device=device,
            threshold=float(head_config["threshold"]),
        )
        record = {
            "epoch": epoch,
            "train_loss": total_loss / max(total_examples, 1),
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(record)
        score = float(val_metrics["macro_auroc"])
        improved = not np.isnan(score) and score > best_score
        if not best_path.exists() or improved:
            if improved:
                best_score = score
            payload = {
                **metadata,
                "epoch": epoch,
                "head_state_dict": head.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_metrics": val_metrics,
                "best_macro_auroc": best_score,
            }
            atomic_torch_save(best_path, payload)
        payload = {
            **metadata,
            "epoch": epoch,
            "head_state_dict": head.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "validation_metrics": val_metrics,
            "best_macro_auroc": best_score,
        }
        atomic_torch_save(last_path, payload)
        atomic_json(history_path, history)

    if not best_path.exists():
        raise FileNotFoundError(f"No best checkpoint is available at {best_path}")
    best = torch.load(best_path, map_location=device, weights_only=False)
    head.load_state_dict(best["head_state_dict"], strict=True)
    atomic_json(
        output_dir / "validation_metrics.json",
        {
            "source_dataset": source,
            "selection_metric": head_config["selection_metric"],
            "best_epoch": int(best["epoch"]),
            **{f"val_{key}": value for key, value in best["validation_metrics"].items()},
        },
    )
    return head, best


def evaluate_cross_dataset(
    *,
    config: dict[str, Any],
    source: str,
    target: str,
    head: LinearMultilabelHead,
    checkpoint: dict[str, Any],
    target_dir: Path,
    output_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    if source == target:
        raise ValueError("Cross-dataset evaluation requires different source and target")
    metrics_path = output_dir / "test_metrics.json"
    if metrics_path.is_file():
        existing = json.loads(metrics_path.read_text(encoding="utf-8"))
        if (
            existing.get("source_dataset") != source
            or existing.get("target_dataset") != target
            or int(existing.get("checkpoint_epoch", -1)) != int(checkpoint["epoch"])
        ):
            raise FileExistsError(f"Conflicting evaluation artifact exists at {metrics_path}")
        return existing
    target_meta, target_chunks = require_complete_embedding(target_dir)
    if target_meta["dataset"] != target or target_meta["split"] != "test":
        raise ValueError("Cross-dataset evaluation may access only target test embeddings")
    for key in (
        "model_identifier",
        "model_path",
        "revision",
        "backend",
        "embedding_dim",
        "preprocessing",
    ):
        if checkpoint.get(key) != target_meta.get(key):
            raise ValueError(f"Source head/target embedding metadata mismatch: {key}")
    before = state_digest(head)
    metrics = evaluate_head(
        head,
        target_chunks,
        batch_size=int(config["head"]["batch_size"]),
        device=device,
        threshold=float(config["head"]["threshold"]),
    )
    if state_digest(head) != before:
        raise RuntimeError("Source head changed during target evaluation")
    result = {
        "model": "tirex_frozen_linear_probe",
        "source_dataset": source,
        "target_dataset": target,
        "split": "test",
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "model_identifier": checkpoint["model_identifier"],
        "model_path": checkpoint["model_path"],
        "revision": checkpoint.get("revision"),
        "backend": checkpoint["backend"],
        "embedding_dim": int(checkpoint["embedding_dim"]),
        "threshold": float(config["head"]["threshold"]),
        "backbone_frozen": True,
        "target_adaptation": False,
        **{f"test_{key}": value for key, value in metrics.items()},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(output_dir / "test_metrics.json", result)
    return result
