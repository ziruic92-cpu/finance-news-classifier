# 门控融合模型诊断报告与修复方案

## 一、现象

| 模型 | 准确率 | Macro F1 |
|------|--------|----------|
| **TF-IDF + Logistic Regression** | **83.06%** | **82.65%** |
| NVDM + GNN | 82.94% | 81.89% |
| DenseNet1D | 78.50% | 77.14% |
| **BERT + TF-IDF 门控融合 (v3)** | **76.36%** | **78.02%** |

BERT 门控融合在所有模型中垫底，比纯 TF-IDF+LR 低 **6.7 个百分点**，说明 BERT 不仅没有帮助，反而在拖后腿。

---

## 二、根本原因（按影响从大到小）

### 原因 1：模型容量与数据量严重不匹配 ⚠️ 最致命

- BERT-base-chinese：**110M 参数**
- 训练集：**1150 条**，其中 54% 是模板/程序生成的合成数据
- 真实标注数据：仅 ~500 条
- 平均文本长度：**22 个字符**（新闻标题），最长 108 字符

> 结论：用 1.1 亿参数的模型去拟合 500 条 22 字的短文本，过拟合是必然的。

### 原因 2：TF-IDF 天然适配关键词驱动型任务 ⭐ 关键

金融新闻标题分类本质上是**关键词匹配任务**：

| 标题 | 关键信号词 | 类别 |
|------|-----------|------|
| "央行下调LPR利率25个基点" | 央行、利率、基点 | 货币政策 |
| "华富科技动能混合A净值上涨3.29%" | 净值上涨 | 理财保险 |
| "美联储降息理由正逐渐消失" | 美联储、降息 | 国际金融 |

TF-IDF 直接捕获这些关键词信号。BERT 的深层语义理解对这种 22 字的短文本**没有增量信息**——22 个字没有"深层语义"可言。

### 原因 3：合成数据污染了 BERT 的语义空间

```
"欧央行宣布下调逆回购利率利率10个基点"  (模板生成，重复"利率")
"证监会上调存款准备金率利率50个基点"    (模板生成，证监会不管这个)
```

模板生成的文本有**不自然的语言模式**。TF-IDF 只统计词频，不受影响；但 BERT 会把这种 unnatural pattern 当作"特征"来学，学到的是模板的 artifact 而非真正的语义。

### 原因 4：门控机制在弱 BERT 特征下退化为噪声源

```
gate = sigmoid( MLP( [h_bert; h_tfidf] ) )   ← 需要学习 400K+ 参数
h = gate * h_bert + (1-gate) * h_tfidf
```

当 BERT 特征 (h_bert) 本身就是噪声时：
- 门控最优策略是 gate → 0（完全信任 TF-IDF）
- 但门控需要数据来学习这个策略——1150 条数据不够
- 结果是 gate 在半信半疑之间摇摆，反而引入了额外的方差

### 原因 5：训练配置问题

- max_len=128 但最长文本只有 108 字符（~60 BERT tokens），大量 padding 稀释 [CLS]
- 5 个 epoch 就 early stop，BERT 还没充分学习
- 没有处理类别不平衡（label 7 仅 49 条 vs label 6 280 条）
- 训练集有 64 条重复文本

### 原因 6：数据增强模块无效

现有的 `TextAugmenter` 是同义词词典方案，词表只有英文单词，**对中文文本完全无效**。

---

## 三、修复方案

### 方案总览

| 优先级 | 修复项 | 预期收益 | 难度 |
|--------|--------|---------|------|
| P0 | 冻结 BERT 底层，只训练最后 2 层 + 分类头 | +4~6% | 低 |
| P0 | TF-IDF 增强：5000 特征 + char ngram(1,3) | +2~3% | 低 |
| P1 | 替换门控为校准集成（calibrated ensemble） | +2~3% | 中 |
| P1 | 加权损失函数处理类别不平衡 | +1~2% | 低 |
| P1 | 添加中文数据增强（回译/随机掩码） | +1~3% | 中 |
| P2 | 训练增强：更长训练、EMA、SWA | +1~2% | 低 |
| P2 | 减少 max_len=64 | 0~1% | 低 |

### 具体修改

#### 修改 1：冻结 BERT 底层（P0）`src/models/bert_fusion.py`

```python
# 冻结 BERT 前 10 层，只训练最后 2 层
for i, layer in enumerate(self.bert.encoder.layer):
    if i < 10:  # BERT-base 共 12 层
        for param in layer.parameters():
            param.requires_grad = False
```

#### 修改 2：增强 TF-IDF 配置（P0）`configs/default.yaml`

```yaml
bert_fusion:
  tfidf_max_features: 5000      # 1000 → 5000
  tfidf_ngram_range: [1, 3]     # [1,1] → [1,3] 字符级 ngram
```

#### 修改 3：校准集成替代门控（P1）`src/models/bert_fusion.py`

不再学习 gate，而是两个分类器分别输出 logits，加权求和：
```python
# BERT 分类头
self.bert_classifier = nn.Linear(768, num_classes)
# TF-IDF 分类头  
self.tfidf_classifier = nn.Linear(768, num_classes)
# 可学习温度参数（标量）
self.temperature = nn.Parameter(torch.tensor(1.0))

def forward(self, input_ids, attention_mask, tfidf_dense):
    h_bert = self.get_bert_features(input_ids, attention_mask)
    h_tfidf = self.tfidf_proj(tfidf_dense)
    
    logits_bert = self.bert_classifier(h_bert)
    logits_tfidf = self.tfidf_classifier(h_tfidf)
    
    # 温度校准后加权
    w = torch.sigmoid(self.temperature)
    return w * logits_bert + (1-w) * logits_tfidf
```

#### 修改 4：加权损失（P1）`scripts/train_bert_fusion.py`

```python
# 类别权重 = 1 / sqrt(count) 缓解不平衡
from collections import Counter
label_counts = Counter(r["label"] for r in train_rows)
weights = [1.0 / np.sqrt(label_counts[i]) for i in range(8)]
weights = torch.tensor(weights / np.sum(weights) * 8).to(device)
criterion = nn.CrossEntropyLoss(weight=weights)
```

#### 修改 5：中文数据增强（P1）`scripts/train_bert_fusion.py`

在 Dataset 中随机进行字符级增强：
```python
# 20% 概率：随机删除 5% 的字符（模拟标题截断/OCR 错误）
# 20% 概率：shuffle 相邻字符（模拟打字错误）
```

#### 修改 6：训练优化（P2）

- max_len: 128 → 64
- epochs: 10 → 20
- patience: 3 → 6
- 添加 Exponential Moving Average (EMA)

#### 修改 7：去除重复数据（P2）

训练前 dedup 64 条重复文本。

---

## 四、预期效果

| 场景 | 预期准确率 |
|------|-----------|
| 当前 v3 基线 | 76.36% |
| P0 修改后（冻结BERT + TF-IDF增强） | **80~82%** |
| P0+P1 全部修改后 | **82~85%** |
| 理想上限（TF-IDF+LR 83.06% + BERT增量） | **~85%** |

---

## 五、为什么集成比门控更适合这个场景

- **门控（Gate）**：假设两个模态都有信息，需要逐样本决定各取多少。当其中一个模态（BERT）质量差时，门控的学习目标变成了"学会忽略 BERT"，白白消耗数据。
- **校准集成（Calibrated Ensemble）**：两个独立分类器各自输出 logits，用标量权重混合。即使 BERT 弱，温度参数可以降到接近 0，不拖累 TF-IDF 的强信号。

对于 1150 条数据的短文本分类，"让 BERT 做辅助而不是当主角"是正确的设计哲学。
