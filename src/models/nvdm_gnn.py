"""
NVDM + 图结构聚合：文档节点特征由 NVDM 的 mu 初始化；
边仅连接「与 k 个最近邻训练文档」（在词袋空间），一阶邻居均值聚合（可视为简化 GNN）。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .nvdm import NVDM


class GraphAgg(nn.Module):
    """h_out = MLP( concat(z_self, mean(z_neighbors) ) )，邻居在训练前基于 bow 的 kNN 确定。"""

    def __init__(self, latent_dim: int, hidden: int, num_classes: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, z_self: torch.Tensor, z_neigh: torch.Tensor) -> torch.Tensor:
        # z_neigh: 邻居 mu 的均值（已 detach 或随 NVDM 更新）
        h = torch.cat([z_self, z_neigh], dim=-1)
        return self.mlp(h)


class NVDMGNNClassifier(nn.Module):
    def __init__(self, nvdm: NVDM, graph_agg: GraphAgg):
        super().__init__()
        self.nvdm = nvdm
        self.graph_agg = graph_agg

    def forward(self, bow: torch.Tensor, z_neigh: torch.Tensor) -> torch.Tensor:
        mu, _ = self.nvdm.encode(bow)
        return self.graph_agg(mu, z_neigh)
