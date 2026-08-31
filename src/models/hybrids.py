"""Serial hybrid models for multi-label ECG classification."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from src.models.mamba import MambaBlock
from src.models.resnet1d import ResidualBlock1D


def _mamba_layers(
    d_model: int,
    num_layers: int,
    d_state: int,
    d_conv: int,
    expand: int,
    dt_rank: int,
    dropout: float,
) -> nn.Sequential:
    return nn.Sequential(
        *[
            MambaBlock(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                dt_rank=dt_rank,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ]
    )


def _resnet1d_features(
    input_channels: int,
    base_channels: int,
    blocks_per_stage: Sequence[int],
    dropout: float,
) -> tuple[nn.Sequential, nn.Sequential, int]:
    stem = nn.Sequential(
        nn.Conv1d(
            input_channels,
            base_channels,
            kernel_size=15,
            stride=2,
            padding=7,
            bias=False,
        ),
        nn.BatchNorm1d(base_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
    )

    channels = base_channels
    stages = []
    for stage_index, num_blocks in enumerate(blocks_per_stage):
        out_channels = base_channels * (2**stage_index)
        for block_index in range(num_blocks):
            stride = 2 if block_index == 0 and stage_index > 0 else 1
            stages.append(
                ResidualBlock1D(
                    channels,
                    out_channels,
                    stride=stride,
                    dropout=dropout,
                )
            )
            channels = out_channels
    return stem, nn.Sequential(*stages), channels


class GRUMambaClassifier(nn.Module):
    """Bidirectional GRU sequence encoder followed by Mamba blocks."""

    def __init__(
        self,
        input_channels: int = 12,
        num_classes: int = 6,
        gru_hidden_size: int = 128,
        gru_layers: int = 1,
        bidirectional: bool = True,
        d_model: int = 128,
        mamba_layers: int = 3,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int = 16,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_channels,
            hidden_size=gru_hidden_size,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        gru_output_size = gru_hidden_size * (2 if bidirectional else 1)
        self.bridge = nn.Linear(gru_output_size, d_model)
        self.mamba_layers = _mamba_layers(
            d_model,
            mamba_layers,
            d_state,
            d_conv,
            expand,
            dt_rank,
            dropout,
        )
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x, _ = self.gru(x)
        x = self.bridge(x)
        x = self.mamba_layers(x)
        x = self.norm(x).mean(dim=1)
        return self.classifier(x)


class MambaGRUClassifier(nn.Module):
    """Mamba sequence encoder followed by a bidirectional GRU."""

    def __init__(
        self,
        input_channels: int = 12,
        num_classes: int = 6,
        d_model: int = 128,
        mamba_layers: int = 3,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int = 16,
        gru_hidden_size: int = 128,
        gru_layers: int = 1,
        bidirectional: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_channels, d_model)
        self.mamba_layers = _mamba_layers(
            d_model,
            mamba_layers,
            d_state,
            d_conv,
            expand,
            dt_rank,
            dropout,
        )
        self.mamba_norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=gru_hidden_size,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        gru_output_size = gru_hidden_size * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(gru_output_size),
            nn.Dropout(dropout),
            nn.Linear(gru_output_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.input_proj(x)
        x = self.mamba_layers(x)
        x = self.mamba_norm(x)
        _, hidden = self.gru(x)
        if self.gru.bidirectional:
            features = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            features = hidden[-1]
        return self.classifier(features)


class ResNet1DMambaClassifier(nn.Module):
    """ResNet1D temporal feature extractor followed by Mamba blocks."""

    def __init__(
        self,
        input_channels: int = 12,
        num_classes: int = 6,
        base_channels: int = 64,
        blocks_per_stage: Sequence[int] = (2, 2, 2, 2),
        d_model: int = 128,
        mamba_layers: int = 3,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int = 16,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.stem, self.stages, resnet_output_channels = _resnet1d_features(
            input_channels,
            base_channels,
            blocks_per_stage,
            dropout,
        )
        self.bridge = nn.Linear(resnet_output_channels, d_model)
        self.mamba_layers = _mamba_layers(
            d_model,
            mamba_layers,
            d_state,
            d_conv,
            expand,
            dt_rank,
            dropout,
        )
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        x = self.bridge(x.transpose(1, 2))
        x = self.mamba_layers(x)
        x = self.norm(x).mean(dim=1)
        return self.classifier(x)


class MambaResNet1DClassifier(nn.Module):
    """Mamba sequence encoder followed by a ResNet1D feature extractor."""

    def __init__(
        self,
        input_channels: int = 12,
        num_classes: int = 6,
        d_model: int = 128,
        mamba_layers: int = 3,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int = 16,
        base_channels: int = 64,
        blocks_per_stage: Sequence[int] = (2, 2, 2, 2),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_channels, d_model)
        self.mamba_layers = _mamba_layers(
            d_model,
            mamba_layers,
            d_state,
            d_conv,
            expand,
            dt_rank,
            dropout,
        )
        self.mamba_norm = nn.LayerNorm(d_model)
        self.stem, self.stages, resnet_output_channels = _resnet1d_features(
            d_model,
            base_channels,
            blocks_per_stage,
            dropout,
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(resnet_output_channels, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.input_proj(x)
        x = self.mamba_layers(x)
        x = self.mamba_norm(x).transpose(1, 2)
        x = self.stem(x)
        x = self.stages(x)
        x = self.pool(x).squeeze(-1)
        return self.classifier(x)
