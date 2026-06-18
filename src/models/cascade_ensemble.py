"""级联集成模型：多个基模型级联，前一个模型的输出作为后一个模型的输入。"""
# 注意：本模块为早期实验性代码，当前未被任何训练脚本使用。
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CascadeEnsemble(nn.Module):
    def __init__(self, models: list[nn.Module], num_classes: int = 5):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.num_models = len(models)
        self.num_classes = num_classes
        
        self.fusion_layers = nn.ModuleList()
        for i in range(self.num_models - 1):
            self.fusion_layers.append(
                nn.Sequential(
                    nn.Linear(num_classes * (i + 2), num_classes),
                    nn.GELU(),
                    nn.Dropout(0.2),
                )
            )
        
        self.final_classifier = nn.Linear(num_classes * self.num_models, num_classes)

    def forward(self, *inputs):
        outputs = []
        
        for i, model in enumerate(self.models):
            if i == 0:
                logits = model(*inputs)
            else:
                prev_concat = torch.cat(outputs, dim=-1)
                combined = torch.cat([inputs[0], prev_concat], dim=-1)
                logits = model(combined)
            
            outputs.append(F.softmax(logits, dim=-1))
        
        final_input = torch.cat(outputs, dim=-1)
        return self.final_classifier(final_input)


class MultiModelCascade(nn.Module):
    def __init__(self, base_models: list[nn.Module], num_classes: int = 5):
        super().__init__()
        self.base_models = nn.ModuleList(base_models)
        self.num_classes = num_classes
        
        self.meta_classifier = nn.Sequential(
            nn.Linear(num_classes * len(base_models), 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, *inputs):
        logits_list = []
        for model in self.base_models:
            if isinstance(inputs[0], tuple):
                logits = model(*inputs)
            else:
                logits = model(inputs[0])
            logits_list.append(logits)
        
        concatenated = torch.cat(logits_list, dim=-1)
        return self.meta_classifier(concatenated)


class WeightedEnsemble(nn.Module):
    def __init__(self, models: list[nn.Module], num_classes: int = 5):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.weights = nn.Parameter(torch.ones(len(models)) / len(models))
        self.num_classes = num_classes

    def forward(self, *inputs):
        outputs = []
        for model in self.models:
            if isinstance(inputs[0], tuple):
                logits = model(*inputs)
            else:
                logits = model(inputs[0])
            outputs.append(logits)
        
        weights = F.softmax(self.weights, dim=0)
        weighted_sum = sum(w * out for w, out in zip(weights, outputs))
        return weighted_sum