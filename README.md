# 中文金融新闻短文本分类

## 提交内容一览

| 内容 | 位置 | 说明 |
|------|------|------|
| 📄 **项目论文** | `project-report/project-report.pdf` | 实证研究论文，12页，含8张图表 |
| 📄 **项目论文源码** | `project-report/project-report.tex` | LaTeX 源码，可编译 |
| 📄 **综述论文** | `survey-report/survey-report.pdf` | 技术综述，11页 |
| 📄 **综述论文源码** | `survey-report/survey-report.tex` | LaTeX 源码，可编译 |
| 📊 **项目答辩PPT** | `project-report.pptx` | 项目汇报演示 |
| 📊 **综述PPT** | `survey-review.pptx` | 综述汇报演示 |
| 💻 **源代码** | `src/` | 模型定义（门控融合、BERT、DenseNet等） |
| 💻 **训练脚本** | `scripts/` | 训练、评估、爬虫、消融实验 |
| 📦 **数据** | `data/splits/` | 训练集/验证集/测试集 |
| ⚙️ **配置** | `configs/default.yaml` | 训练超参数配置 |
| 📖 **说明** | `README.md` | 本文件 |

---

## 👥 成员贡献

📍 **位于两篇论文末尾（作者简介前），打开 PDF 翻到最后即可看到。**

### 项目论文（project-report.pdf）

| 成员 | 贡献内容 |
|------|----------|
| **陈梓锐** | 模型架构设计、门控融合算法实现、论文撰写与修改、实验设计与分析、项目总协调 |
| **李昊岳** | 金融新闻数据采集（双平台爬虫开发）、数据清洗与预处理、合成数据生成（模板+近义词替换）、Gradio前端部署 |
| **詹殊言** | 前期技术探索（TF-IDF+LR、DenseNet、NVDM+GNN基线实现与评估）、文献调研与综述撰写 |
| **杨艺涵** | 消融实验设计与执行、数据分析与可视化、训练脚本维护 |

### 综述论文（survey-report.pdf）

| 成员 | 贡献内容 |
|------|----------|
| **陈梓锐** | BERT及预训练模型之后内容撰写、图神经网络与知识增强章节、综述统稿与修改 |
| **李昊岳** | 深度学习方法（TextCNN、DenseNet、RNN/注意力机制）章节撰写、实验对比分析 |
| **杨艺涵** | 机器学习方法（TF-IDF、朴素贝叶斯、SVM、逻辑回归）章节撰写、未来展望与结论 |
| **詹殊言** | 早期规则与词典方法章节撰写、方法对比表制作、参考文献整理 |

---

## 项目简介

基于 BERT+TF-IDF 逐元素门控融合的中文金融新闻标题 8 分类系统。

**核心结果：**

| 指标 | 数值 |
|------|------|
| 最佳准确率 | **89.09%** |
| 最佳宏平均 F1 | **90.48%** |
| 数据规模 | 1462 条标注样本（8类） |
| 文本平均长度 | 22 字符 |

---

## 核心模型

**逐元素门控特征融合：** BERT 语义特征与 TF-IDF 统计特征通过 768 维可学习门控向量逐维度自适应加权。

```
h_bert (BERT语义, 768d)  ──┐
                          ├── concat → MLP → sigmoid → gate(768d)
h_tfidf (TF-IDF统计, 768d) ─┘
                          
h = gate ⊙ h_bert + (1-gate) ⊙ h_tfidf → 分类头 → 8类输出
```

**关键配置：**
- BERT: bert-base-chinese（冻结前10层，微调最后2层）
- TF-IDF: 字符级 n-gram(1,3)，5000 特征
- 优化器: AdamW，分层学习率（BERT 5e-5 / 其他 2e-3）
- 早停: 验证集 F1 连续 8 轮无提升终止

---

## 实验结果

| 方法 | 准确率 | 宏F1 |
|------|--------|------|
| TF-IDF+LR | 84.55% | 84.77% |
| BERT微调 | 70.00% | 70.00% |
| DenseNet+TF-IDF | 82.48% | 81.83% |
| 直接拼接 | 74.18% | 75.72% |
| 校准集成 | 84.09% | 85.17% |
| **门控融合（本文）** | **89.09%** | **90.48%** |

---

## 运行说明

```bash
# 训练最佳模型
python scripts/train_v7.py

# 评估所有模型
python scripts/eval_all.py

# 启动 Gradio 前端
python scripts/frontend_gradio.py
```

> 首次运行需下载 bert-base-chinese 模型（自动从 HuggingFace 下载）。
> 如遇网络问题，设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`
