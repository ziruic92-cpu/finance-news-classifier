"""多头交叉注意力融合模型：BERT序列特征与TF-IDF特征通过交叉注意力机制进行深度交互。"""
# 注意：本模块为早期实验性代码，当前未被任何训练脚本使用。
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel


class CrossAttentionFusion(nn.Module):
    def __init__(self, dim: int = 768, num_heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        attn_output, _ = self.multihead_attn(query.unsqueeze(1), key_value.unsqueeze(1), key_value.unsqueeze(1))
        attn_output = attn_output.squeeze(1)
        fused = torch.cat([query, attn_output], dim=-1)
        return self.norm(self.proj(fused))


class BertCrossAttentionFusion(nn.Module):
    def __init__(
        self,
        tfidf_vocab_size: int,
        num_classes: int = 5,
        bert_model_name: str = "bert-base-uncased",
        dropout: float = 0.3,
    ):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_model_name)
        self.bert_dim = 768
        
        self.tfidf_proj = nn.Sequential(
            nn.Linear(tfidf_vocab_size, self.bert_dim),
            nn.GELU(),
            nn.LayerNorm(self.bert_dim),
        )
        
        self.cross_attn = CrossAttentionFusion(dim=self.bert_dim)
        
        self.classifier = nn.Sequential(
            nn.Linear(self.bert_dim, self.bert_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.bert_dim // 2, num_classes),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        tfidf_dense: torch.Tensor,
    ) -> torch.Tensor:
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        h_s = bert_out.last_hidden_state[:, 0, :]
        
        h_t = self.tfidf_proj(tfidf_dense)
        
        fused = self.cross_attn(h_s, h_t)
        
        return self.classifier(fused)