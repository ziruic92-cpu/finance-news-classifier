"""1D DenseNet 风格文本分类（嵌入 + 1D 卷积密集块）。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _DenseLayer1d(nn.Module):
    def __init__(self, in_ch: int, growth_rate: int, bn_size: int = 4):
        super().__init__()
        inter = bn_size * growth_rate
        self.bn1 = nn.BatchNorm1d(in_ch)
        self.conv1 = nn.Conv1d(in_ch, inter, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(inter)
        self.conv2 = nn.Conv1d(inter, growth_rate, kernel_size=3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(F.relu(self.bn1(x)))
        y = self.conv2(F.relu(self.bn2(y)))
        return torch.cat([x, y], dim=1)


class _DenseBlock1d(nn.Module):
    def __init__(self, in_ch: int, num_layers: int, growth_rate: int):
        super().__init__()
        layers = []
        c = in_ch
        for _ in range(num_layers):
            layers.append(_DenseLayer1d(c, growth_rate))
            c += growth_rate
        self.layers = nn.ModuleList(layers)
        self.out_channels = c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _Transition1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(in_ch)
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.pool = nn.AvgPool1d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(F.relu(self.bn(x)))
        x = self.pool(x)
        return x


class DenseNet1DText(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 128,
        growth_rate: int = 32,
        block_layers: tuple[int, ...] = (4, 4, 4),
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        c_in = embed_dim
        blocks: list[nn.Module] = []
        trans: list[nn.Module] = []
        c = c_in
        for i, n in enumerate(block_layers):
            blk = _DenseBlock1d(c, n, growth_rate)
            c = blk.out_channels
            blocks.append(blk)
            if i < len(block_layers) - 1:
                out_ch = max(c // 2, growth_rate * 2)
                trans.append(_Transition1d(c, out_ch))
                c = out_ch
        self.blocks = nn.ModuleList(blocks)
        self.transitions = nn.ModuleList(trans)
        self.bn = nn.BatchNorm1d(c)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(c, num_classes)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # x: (B, L)
        x = self.embed(token_ids).transpose(1, 2)  # (B, C, L)
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i < len(self.transitions):
                x = self.transitions[i](x)
        x = F.relu(self.bn(x))
        x = x.mean(dim=-1)
        x = self.dropout(x)
        return self.fc(x)
