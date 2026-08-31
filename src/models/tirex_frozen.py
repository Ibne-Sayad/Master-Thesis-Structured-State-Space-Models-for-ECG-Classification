"""Frozen TiRex feature extraction and the minimal ECG multilabel head."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


class LinearMultilabelHead(nn.Module):
    """Exactly one linear projection from a TiRex embedding to ECG logits."""

    def __init__(self, embedding_dim: int, num_classes: int = 6) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        self.embedding_dim = int(embedding_dim)
        self.num_classes = int(num_classes)
        self.linear = nn.Linear(self.embedding_dim, self.num_classes)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        if embeddings.ndim != 2 or embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Expected embeddings [B,{self.embedding_dim}], got {tuple(embeddings.shape)}"
            )
        return self.linear(embeddings)


def _official_embedding_model(
    *,
    model_path: str,
    device: str,
    backend: str,
    batch_size: int,
    compile_model: bool,
    revision: str | None,
    cache_dir: str | Path | None,
    data_augmentation: bool,
) -> nn.Module:
    """Construct the official embedding class with configurable weight loading.

    TiRexEmbedding hard-codes ``NX-AI/TiRex`` in its constructor. This small
    constructor override retains its official forward/aggregation code while
    allowing an offline local checkpoint, pinned revision, and explicit backend.
    """

    try:
        from tirex import load_model
        from tirex.models.embedding import TiRexEmbedding
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise RuntimeError(
            "TiRex is not installed. Create an isolated environment using "
            "requirements-tirex.txt; the main project environment is unchanged."
        ) from exc

    class ConfigurableTiRexEmbedding(TiRexEmbedding):
        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.data_augmentation = data_augmentation
            self.number_of_patches = 8
            self.batch_size = batch_size
            self.device = device
            self._compile = compile_model
            hf_kwargs: dict[str, Any] = {}
            if revision:
                hf_kwargs["revision"] = revision
            if cache_dir:
                hf_kwargs["cache_dir"] = str(cache_dir)
            try:
                self.model = load_model(
                    path=model_path,
                    device=device,
                    backend=backend,
                    compile=compile_model,
                    hf_kwargs=hf_kwargs or None,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load TiRex weights from {model_path!r}. If the compute "
                    "node has no internet access, provide --model-path pointing to a "
                    "local model.ckpt or pre-populate --cache-dir."
                ) from exc

    return ConfigurableTiRexEmbedding()


class FrozenTiRexEmbedder(nn.Module):
    """A permanently frozen, evaluation-only wrapper around TiRexEmbedding."""

    def __init__(
        self,
        *,
        model_path: str = "NX-AI/TiRex",
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        device: str = "cpu",
        backend: str = "torch",
        batch_size: int = 32,
        compile_model: bool = False,
        data_augmentation: bool = False,
        embedding_model: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if data_augmentation:
            raise ValueError("The approved protocol requires data_augmentation=false")
        self.model_path = str(model_path)
        self.revision = revision
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.device_name = str(device)
        self.backend = backend
        self.batch_size = int(batch_size)
        self.embedding_model = embedding_model or _official_embedding_model(
            model_path=self.model_path,
            device=self.device_name,
            backend=self.backend,
            batch_size=self.batch_size,
            compile_model=compile_model,
            revision=revision,
            cache_dir=cache_dir,
            data_augmentation=False,
        )
        self._freeze()

    def _freeze(self) -> None:
        self.embedding_model.eval()
        for parameter in self.embedding_model.parameters():
            parameter.requires_grad_(False)
        super().train(False)

    def assert_frozen(self) -> None:
        trainable = [name for name, p in self.embedding_model.named_parameters() if p.requires_grad]
        if trainable:
            raise RuntimeError(f"TiRex backbone has trainable parameters: {trainable[:5]}")
        if self.embedding_model.training:
            raise RuntimeError("TiRex backbone must remain in eval mode")

    def train(self, mode: bool = True) -> "FrozenTiRexEmbedder":
        # Intentionally ignore requests to enter training mode.
        self._freeze()
        return self

    @torch.no_grad()
    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        if signals.ndim != 3:
            raise ValueError(f"Expected ECG [B,leads,time], got {tuple(signals.shape)}")
        self.assert_frozen()
        embeddings = self.embedding_model(signals)
        if embeddings.ndim != 2 or embeddings.shape[0] != signals.shape[0]:
            raise RuntimeError(
                "Official TiRex embedding returned unexpected shape "
                f"{tuple(embeddings.shape)} for input {tuple(signals.shape)}"
            )
        # Clone outside inference-mode semantics so cached/synthetic embeddings can
        # subsequently participate in gradient computation through the head only.
        return embeddings.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()

    @torch.no_grad()
    def infer_embedding_dim(self, sample: torch.Tensor) -> int:
        if sample.ndim == 2:
            sample = sample.unsqueeze(0)
        return int(self(sample).shape[1])
