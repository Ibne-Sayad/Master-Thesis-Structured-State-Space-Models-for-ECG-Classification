"""Mamba-style selective state-space model for multi-label ECG classification."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SelectiveSSM(nn.Module):
    """Input-dependent state-space layer used inside a Mamba block."""

    def __init__(
        self,
        d_inner: int,
        d_state: int = 16,
        dt_rank: int = 16,
    ) -> None:
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner)
        self.a_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(d_inner, 1))
        self.d = nn.Parameter(torch.ones(d_inner))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        params = self.x_proj(x)
        dt, b, c = torch.split(params, [self.dt_proj.in_features, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        a = -torch.exp(self.a_log.float())
        state = x.new_zeros(batch_size, self.d_inner, self.d_state)
        outputs = []

        for step in range(seq_len):
            x_t = x[:, step]
            dt_t = dt[:, step]
            b_t = b[:, step]
            c_t = c[:, step]
            d_a = torch.exp(dt_t.unsqueeze(-1) * a.unsqueeze(0))
            d_b = dt_t.unsqueeze(-1) * b_t.unsqueeze(1)
            state = state * d_a + x_t.unsqueeze(-1) * d_b
            y_t = torch.sum(state * c_t.unsqueeze(1), dim=-1) + self.d * x_t
            outputs.append(y_t)

        return torch.stack(outputs, dim=1)


class MambaBlock(nn.Module):
    """Mamba-style block with depthwise temporal convolution and selective SSM."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int = 16,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        d_inner = d_model * expand
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * d_inner)
        self.conv = nn.Conv1d(
            d_inner,
            d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=d_inner,
        )
        self.ssm = SelectiveSSM(d_inner=d_inner, d_state=d_state, dt_rank=dt_rank)
        self.out_proj = nn.Linear(d_inner, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x, gate = self.in_proj(self.norm(x)).chunk(2, dim=-1)
        x = self.conv(x.transpose(1, 2))[..., : x.size(1)].transpose(1, 2)
        x = F.silu(x)
        x = self.ssm(x)
        x = x * F.silu(gate)
        x = self.out_proj(x)
        return residual + self.dropout(x)


class MambaClassifier(nn.Module):
    """Mamba-style classifier for ECG tensors shaped [batch, channels, time]."""

    def __init__(
        self,
        input_channels: int = 12,
        num_classes: int = 6,
        d_model: int = 128,
        num_layers: int = 4,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int = 16,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_channels, d_model)
        self.layers = nn.Sequential(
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
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.input_proj(x)
        x = self.layers(x)
        x = self.norm(x)
        x = x.mean(dim=1)
        return self.classifier(x)


class MambaLSTMClassifier(nn.Module):
    """Hybrid Mamba-LSTM classifier for ECG tensors shaped [batch, channels, time]."""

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
        lstm_hidden_size: int = 128,
        lstm_layers: int = 1,
        bidirectional: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_channels, d_model)
        self.mamba_layers = nn.Sequential(
            *[
                MambaBlock(
                    d_model=d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    dt_rank=dt_rank,
                    dropout=dropout,
                )
                for _ in range(mamba_layers)
            ]
        )
        self.mamba_norm = nn.LayerNorm(d_model)
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        lstm_output_size = lstm_hidden_size * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(lstm_output_size),
            nn.Dropout(dropout),
            nn.Linear(lstm_output_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.input_proj(x)
        x = self.mamba_layers(x)
        x = self.mamba_norm(x)
        _, (hidden, _) = self.lstm(x)
        if self.lstm.bidirectional:
            features = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            features = hidden[-1]
        return self.classifier(features)
