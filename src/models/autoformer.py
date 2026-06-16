"""Autoformer baseline for multi-label ECG classification."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class SeriesDecomposition(nn.Module):
    """Moving-average decomposition into seasonal and trend components."""

    def __init__(self, kernel_size: int = 25) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        padding = (self.kernel_size - 1) // 2
        trend = F.avg_pool1d(
            x.transpose(1, 2),
            kernel_size=self.kernel_size,
            stride=1,
            padding=padding,
        ).transpose(1, 2)
        seasonal = x - trend
        return seasonal, trend


class AutoCorrelation(nn.Module):
    """FFT autocorrelation attention used by Autoformer."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        factor: float = 1.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.factor = factor
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        q_fft = torch.fft.rfft(q, dim=2)
        k_fft = torch.fft.rfft(k, dim=2)
        corr = torch.fft.irfft(q_fft * torch.conj(k_fft), n=seq_len, dim=2)
        scores = corr.mean(dim=(1, 3))
        top_k = max(1, min(seq_len, int(self.factor * math.log(seq_len))))
        weights, delays = torch.topk(scores, k=top_k, dim=-1)
        weights = torch.softmax(weights, dim=-1)

        output = torch.zeros_like(v)
        for index in range(top_k):
            shifted = torch.stack(
                [torch.roll(v[batch], shifts=-int(delays[batch, index]), dims=1) for batch in range(batch_size)],
                dim=0,
            )
            output = output + shifted * weights[:, index].view(batch_size, 1, 1, 1)

        output = self._merge_heads(output)
        return self.out_proj(self.dropout(output))

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)
        return x.transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, seq_len, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch_size, seq_len, self.num_heads * self.head_dim)


class AutoformerEncoderLayer(nn.Module):
    """Autoformer encoder layer with decomposition after attention and feed-forward blocks."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        dim_feedforward: int = 256,
        moving_avg: int = 25,
        factor: float = 1.0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.auto_correlation = AutoCorrelation(
            d_model=d_model,
            num_heads=num_heads,
            factor=factor,
            dropout=dropout,
        )
        self.decomp1 = SeriesDecomposition(moving_avg)
        self.decomp2 = SeriesDecomposition(moving_avg)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.auto_correlation(x))
        x, _ = self.decomp1(x)
        x = x + self.dropout(self.feed_forward(x))
        x, _ = self.decomp2(x)
        return x


class AutoformerClassifier(nn.Module):
    """Autoformer classifier for ECG tensors shaped [batch, channels, time]."""

    def __init__(
        self,
        input_channels: int = 12,
        num_classes: int = 6,
        d_model: int = 128,
        num_layers: int = 3,
        num_heads: int = 8,
        dim_feedforward: int = 256,
        moving_avg: int = 25,
        factor: float = 1.0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_channels, d_model)
        self.input_decomp = SeriesDecomposition(moving_avg)
        self.layers = nn.Sequential(
            *[
                AutoformerEncoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    dim_feedforward=dim_feedforward,
                    moving_avg=moving_avg,
                    factor=factor,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.input_proj(x)
        seasonal, trend = self.input_decomp(x)
        x = self.layers(seasonal) + trend
        x = self.norm(x)
        x = x.mean(dim=1)
        return self.classifier(x)
