"""NVDM 风格神经变分文档模型：词袋输入，重构 + KL。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class NVDM(nn.Module):
    def __init__(self, vocab_size: int, latent_dim: int = 64, hidden_dim: int = 256):
        super().__init__()
        self.vocab_size = vocab_size
        self.latent_dim = latent_dim
        self.enc = nn.Sequential(
            nn.Linear(vocab_size, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, vocab_size),
        )

    def encode(self, bow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(bow)
        return self.mu(h), self.logvar(h)

    def reparam(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, bow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(bow)
        z = self.reparam(mu, logvar)
        logits = self.dec(z)
        return logits, mu, logvar

    @staticmethod
    def loss_components(bow: torch.Tensor, logits: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        # 多项式/交叉熵重构（词袋归一化频率作为目标分布的近似：用 log-softmax 与 bow 点积）
        bow_n = bow / (bow.sum(dim=-1, keepdim=True) + 1e-8)
        logp = F.log_softmax(logits, dim=-1)
        recon = -(bow_n * logp).sum(dim=-1).mean()
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon + kl

    @torch.no_grad()
    def encode_mu(self, bow: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encode(bow)
        return mu
