"""
BERT + TF-IDF+LR 校准集成模型 (v4)

核心理念变更（vs v3.1）:
  1. TF-IDF 分支直接使用预训练的 TF-IDF+LogisticRegression
     → 继承独立 TF-IDF+LR 的 ~83% 强信号，不再从头训练神经网络 head
  2. BERT 分支只学 TF-IDF 捕获不到的残差信息
     → BERT 是"补丁"而非"主角"
  3. 可学习温度加权 → 自动决定 BERT 贡献多少
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np


class BertTfidfLRCalibratedEnsemble(nn.Module):
    """
    BERT 分支 (可训练) + TF-IDF+LR 分支 (预训练，冻结)

    两个分支各自输出 logits，通过可学习温度加权融合:
      logits = w_bert * logits_bert + (1-w_bert) * logits_lr
    """

    def __init__(
        self,
        num_classes: int = 8,
        bert_model_name: str = "bert-base-chinese",
        dropout: float = 0.3,
        freeze_bert_layers: int = 10,
        use_layer_aggregation: bool = True,
    ):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_model_name)
        self.bert_dim = 768
        self.num_classes = num_classes

        # 冻结 BERT 底层
        self._freeze_bert_layers(freeze_bert_layers)

        # BERT 分类头
        self.bert_head = nn.Sequential(
            nn.Linear(self.bert_dim, self.bert_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(self.bert_dim // 2),
            nn.Linear(self.bert_dim // 2, num_classes),
        )

        # 可学习温度（BERT 权重初始 ~0.2，先验假设 BERT 贡献较小）
        self.logit_temperature = nn.Parameter(torch.tensor(-1.4))  # sigmoid(-1.4) ≈ 0.2

        # TF-IDF+LR 相关（后续通过 set_tfidf_lr 注入）
        self.vectorizer: TfidfVectorizer | None = None
        self.lr_classifier: LogisticRegression | None = None

        self.use_layer_aggregation = use_layer_aggregation
        self._init_heads()

    def _freeze_bert_layers(self, n_freeze: int):
        for i, layer in enumerate(self.bert.encoder.layer):
            if i < n_freeze:
                for param in layer.parameters():
                    param.requires_grad = False
        for param in self.bert.embeddings.parameters():
            param.requires_grad = False

    def _init_heads(self):
        for name, param in self.named_parameters():
            if "bert" in name:
                continue
            if "layernorm" in name.lower():
                continue
            if param.dim() >= 2:
                nn.init.xavier_uniform_(param, gain=0.5)
            elif param.dim() == 1:
                nn.init.uniform_(param, -0.1, 0.1)

    def set_tfidf_lr(self, vectorizer, lr_classifier):
        """注入预训练的 TF-IDF 向量化器和逻辑回归分类器"""
        self.vectorizer = vectorizer
        self.lr_classifier = lr_classifier

    @torch.no_grad()
    def _tfidf_lr_logits(self, texts: list[str]) -> torch.Tensor:
        """使用预训练 TF-IDF+LR 计算 logits（冻结，无梯度）"""
        if self.vectorizer is None or self.lr_classifier is None:
            raise RuntimeError("TF-IDF+LR not set. Call set_tfidf_lr() first.")
        X = self.vectorizer.transform(texts)
        # LogisticRegression.decision_function 返回 logits (未归一化)
        logits_np = self.lr_classifier.decision_function(X)
        return torch.from_numpy(logits_np.astype(np.float32))

    def _get_bert_features(self, input_ids, attention_mask) -> torch.Tensor:
        if self.use_layer_aggregation:
            output = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            hidden = output.hidden_states
            layer_cls = torch.stack([h[:, 0, :] for h in hidden[-4:]], dim=0)
            return layer_cls.mean(dim=0)
        else:
            bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            return bert_out.last_hidden_state[:, 0, :]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        raw_texts: list[str],
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            input_ids, attention_mask: BERT inputs
            raw_texts: list[str] — 原始文本，供 TF-IDF+LR 使用

        Returns:
            dict with logits, logits_bert, logits_lr, bert_weight
        """
        h_bert = self._get_bert_features(input_ids, attention_mask)
        logits_bert = self.bert_head(h_bert)

        logits_lr = self._tfidf_lr_logits(raw_texts).to(logits_bert.device)

        bert_weight = torch.sigmoid(self.logit_temperature)
        logits = bert_weight * logits_bert + (1.0 - bert_weight) * logits_lr

        return {
            "logits": logits,
            "logits_bert": logits_bert,
            "logits_lr": logits_lr,
            "bert_weight": bert_weight,
        }


# 向后兼容
BertTfidfCalibratedEnsemble = BertTfidfLRCalibratedEnsemble


# ============================================================
# BertTfidfGatedFusion — 向后兼容别名
# 原先定义在此文件中，后被移除。从 bert_fusion_v2 引入完整实现。
# ============================================================

from .bert_fusion_v2 import BertTfidfSimpleGatedFusion as BertTfidfGatedFusion
