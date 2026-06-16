"""PatchTST baseline for multi-label ECG classification."""

from __future__ import annotations

import torch
from torch import nn


class PatchTSTClassifier(nn.Module):
    """PatchTST classifier for ECG tensors shaped [batch, channels, time]."""

    def __init__(
        self,
        input_channels: int = 12,
        num_classes: int = 6,
        signal_length: int = 1000,
        patch_length: int = 50,
        stride: int = 25,
        d_model: int = 128,
        num_layers: int = 3,
        num_heads: int = 8,
        dim_feedforward: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if patch_length > signal_length:
            raise ValueError("patch_length must be less than or equal to signal_length")
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.input_channels = input_channels
        self.patch_length = patch_length
        self.stride = stride
        num_patches = ((signal_length - patch_length) // stride) + 1
        num_tokens = input_channels * num_patches

        self.patch_embedding = nn.Linear(patch_length, d_model)
        self.channel_embedding = nn.Parameter(torch.zeros(1, input_channels, 1, d_model))
        self.position_embedding = nn.Parameter(torch.zeros(1, 1, num_patches, d_model))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

        nn.init.trunc_normal_(self.channel_embedding, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patches = x.unfold(dimension=-1, size=self.patch_length, step=self.stride)
        x = self.patch_embedding(patches)
        x = x + self.channel_embedding + self.position_embedding
        x = x.flatten(1, 2)
        cls_token = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = self.encoder(x)
        x = self.norm(x[:, 0])
        return self.classifier(x)
