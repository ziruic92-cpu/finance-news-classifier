"""
BERT + TF-IDF 多头门控融合 v2 (优化版)

优化点:
  1. 多头门控: 将768维拆分为H个头, 每头独立门控 → 细粒度特征选择
  2. 残差融合: h = gate*h_s + (1-gate)*h_t + α*h_s  → 保留BERT语义
  3. 注意力门控: 用cross-attention替代MLP gate → 更好的模态交互
  4. Layer-wise BERT: 聚合最后4层CLS → 多层次语义
  5. 正则化增强: Dropout + LayerNorm 在门控输出上
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel


class BertTfidfMultiHeadGatedFusion(nn.Module):
    def __init__(
        self,
        tfidf_vocab_size: int,
        num_classes: int = 8,
        proj_dim: int = 256,
        bert_model_name: str = "bert-base-chinese",
        dropout: float = 0.3,
        num_heads: int = 4,
        use_layer_aggregation: bool = True,
        residual_fusion: bool = True,
    ):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_model_name)
        self.bert_dim = 768
        self.num_heads = num_heads
        self.head_dim = self.bert_dim // num_heads   # 192
        self.use_layer_aggregation = use_layer_aggregation
        self.residual_fusion = residual_fusion

        # TF-IDF投影: 多层投影增强表达能力
        self.tfidf_proj = nn.Sequential(
            nn.Linear(tfidf_vocab_size, 1536),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(1536, self.bert_dim),
            nn.GELU(),
            nn.LayerNorm(self.bert_dim),
        )

        # 多头门控: 每个头有独立的 query/key/value 投影
        self.gate_query = nn.Linear(self.bert_dim, self.bert_dim)
        self.gate_key = nn.Linear(self.bert_dim, self.bert_dim)
        self.gate_value = nn.Linear(self.bert_dim, self.bert_dim)

        self.gate_norm = nn.LayerNorm(self.bert_dim)
        self.gate_dropout = nn.Dropout(0.1)

        # 残差权重 (可学习)
        if residual_fusion:
            self.residual_weight = nn.Parameter(torch.tensor(0.3))

        # 分类头: 加深+增强正则
        self.classifier = nn.Sequential(
            nn.Linear(self.bert_dim, self.bert_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(self.bert_dim),
            nn.Linear(self.bert_dim, self.bert_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(self.bert_dim // 2, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for name, param in self.named_parameters():
            if "bert" in name:
                continue
            if param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif param.dim() == 1:
                nn.init.zeros_(param)

    def _multi_head_gate(self, h_s: torch.Tensor, h_t: torch.Tensor) -> torch.Tensor:
        """多头注意力门控: 用BERT特征query TF-IDF特征, 生成门控向量"""
        B = h_s.shape[0]
        D = self.bert_dim
        H = self.num_heads
        d = self.head_dim

        q = self.gate_query(h_s).view(B, H, d)  # (B, H, d)
        k = self.gate_key(h_t).view(B, H, d)     # (B, H, d)
        v = self.gate_value(h_t).view(B, H, d)   # (B, H, d)

        # Scaled dot-product attention: h_s attends to h_t
        attn_weights = torch.softmax((q * k).sum(dim=-1, keepdim=True) / (d ** 0.5), dim=-1)
        gate_raw = (attn_weights * v).view(B, D)  # (B, D)

        gate = torch.sigmoid(gate_raw)
        gate = self.gate_dropout(gate)
        gate = self.gate_norm(gate)
        return gate

    def _bert_layer_aggregate(self, input_ids, attention_mask) -> torch.Tensor:
        """聚合BERT最后4层的[CLS]表示"""
        output = self.bert(
            input_ids=input_ids, attention_mask=attention_mask,
            output_hidden_states=True
        )
        # 最后4层 hidden states: [-4], [-3], [-2], [-1]
        hidden = output.hidden_states
        layer_cls = torch.stack([h[:, 0, :] for h in hidden[-4:]], dim=0)  # (4, B, 768)
        h_s = layer_cls.mean(dim=0)  # (B, 768)
        return h_s

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        tfidf_dense: torch.Tensor,
    ) -> torch.Tensor:
        # BERT特征
        if self.use_layer_aggregation:
            h_s = self._bert_layer_aggregate(input_ids, attention_mask)
        else:
            bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            h_s = bert_out.last_hidden_state[:, 0, :]

        # TF-IDF特征
        h_t = self.tfidf_proj(tfidf_dense)

        # 多头注意力门控
        gate = self._multi_head_gate(h_s, h_t)

        # 融合
        if self.residual_fusion:
            h = gate * h_s + (1.0 - gate) * h_t + self.residual_weight * h_s
        else:
            h = gate * h_s + (1.0 - gate) * h_t

        return self.classifier(h)


# 为向后兼容保留旧名
BertTfidfGatedFusionV2 = BertTfidfMultiHeadGatedFusion


# ─── 消融变体 ───

class BertTfidfSimpleGatedFusion(nn.Module):
    """基线: 原始门控 + 增强TF-IDF投影 + 更深分类头"""
    def __init__(self, tfidf_vocab_size, num_classes=8, proj_dim=256,
                 bert_model_name="bert-base-chinese", dropout=0.3):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_model_name)
        self.bert_dim = 768

        self.tfidf_proj = nn.Sequential(
            nn.Linear(tfidf_vocab_size, self.bert_dim),
            nn.GELU(),
            nn.LayerNorm(self.bert_dim),
        )

        self.gate = nn.Sequential(
            nn.Linear(self.bert_dim * 2, proj_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(proj_dim, self.bert_dim),
            nn.Sigmoid(),
        )

        self.classifier = nn.Sequential(
            nn.Linear(self.bert_dim, self.bert_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(self.bert_dim),
            nn.Linear(self.bert_dim, self.bert_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(self.bert_dim // 2, num_classes),
        )

    def forward(self, input_ids, attention_mask, tfidf_dense):
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        h_s = bert_out.last_hidden_state[:, 0, :]
        h_t = self.tfidf_proj(tfidf_dense)
        gate_input = torch.cat([h_s, h_t], dim=-1)
        gate = self.gate(gate_input)
        h = gate * h_s + (1 - gate) * h_t
        return self.classifier(h)
