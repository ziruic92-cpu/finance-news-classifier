"""特征层融合：TF-IDF 稠密投影 + DenseNet1D 池化向量 concat 后分类。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .densenet1d import DenseNet1DText


class FusionModel(nn.Module):
    def __init__(
        self,
        tfidf_vocab_size: int,
        seq_vocab_size: int,
        num_classes: int,
        proj_dim: int = 128,
        densenet_kwargs: dict | None = None,
        dropout: float = 0.25,
    ):
        super().__init__()
        densenet_kwargs = densenet_kwargs or {}
        self.tfidf_proj = nn.Linear(tfidf_vocab_size, proj_dim)
        self.densenet = DenseNet1DText(vocab_size=seq_vocab_size, num_classes=proj_dim, **densenet_kwargs)
        # 替换 densenet 最后一层：DenseNet1DText 内部 fc 已是 num_classes；我们传入 num_classes=proj_dim
        fused_in = proj_dim * 2
        self.ln = nn.LayerNorm(fused_in)
        self.head = nn.Sequential(
            nn.Linear(fused_in, fused_in // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fused_in // 2, num_classes),
        )

    def forward(self, tfidf_dense: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        # tfidf_dense: (B, V)
        h_t = self.tfidf_proj(tfidf_dense)
        # densenet 输出 proj_dim 维（作为特征，不是最终类）
        h_s = self._densenet_features(token_ids)
        h = torch.cat([h_t, h_s], dim=-1)
        h = self.ln(h)
        return self.head(h)

    def _densenet_features(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.densenet.embed(token_ids).transpose(1, 2)
        for i, blk in enumerate(self.densenet.blocks):
            x = blk(x)
            if i < len(self.densenet.transitions):
                x = self.densenet.transitions[i](x)
        x = F.relu(self.densenet.bn(x))
        x = x.mean(dim=-1)
        x = self.densenet.dropout(x)
        return self.densenet.fc(x)
