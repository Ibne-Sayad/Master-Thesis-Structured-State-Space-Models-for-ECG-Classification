"""Vanilla RNN baseline for multi-label ECG classification."""

from __future__ import annotations

import torch
from torch import nn


class RNNClassifier(nn.Module):
    """Vanilla RNN classifier for ECG tensors shaped [batch, channels, time]."""

    def __init__(
        self,
        input_channels: int = 12,
        num_classes: int = 6,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        self.rnn = nn.RNN(
            input_size=input_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        output_size = hidden_size * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(output_size),
            nn.Dropout(dropout),
            nn.Linear(output_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        _, hidden = self.rnn(x)
        if self.rnn.bidirectional:
            features = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            features = hidden[-1]
        return self.classifier(features)
