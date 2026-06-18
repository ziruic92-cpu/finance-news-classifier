# 实验指标汇总

| 实验 | 数据集 | 分类数 | 测试样本 | 准确率 | Macro F1 |
|------|--------|--------|----------|--------|----------|
| baseline_densenet1d | 20newsgroups_5class | 5 | 856 | 0.7850 | 0.7714 |
| baseline_nvdm_gnn | 20newsgroups_5class | 5 | 856 | 0.8294 | 0.8189 |
| baseline_tfidf_lr | splits_v4 | 8 | 220 | 0.8455 | 0.8477 |
| bert_fusion | splits_v4 | 8 | 220 | 0.8409 | 0.8517 |
| bert_fusion_expA_baseline_tfidf | splits_v3 | 8 | 275 | 0.7600 | 0.7681 |
| bert_fusion_expB_multihead_ce | splits_v3 | 8 | 275 | 0.7418 | 0.7572 |
| bert_fusion_expC_multihead_focal | splits_v3 | 8 | 275 | 0.7636 | 0.7739 |
| bert_fusion_expD_simple_focal | splits_v3 | 8 | 275 | 0.7527 | 0.7526 |
| bert_fusion_v4 | splits_v3 | 8 | 275 | 0.7564 | 0.7638 |
| bert_fusion_v5 | splits_v3 | 8 | 275 | 0.3382 | 0.2003 |
| bert_fusion_v7 | splits_v7 | 8 | 551 | 0.8966 | 0.7368 |
| bert_fusion_v8 | unknown | 0 | 0 | 0.7636 | 0.7714 |
| bert_fusion_v9 | unknown | 0 | 0 | 0.7600 | 0.7651 |
| fusion | 20newsgroups_5class | 5 | 856 | 0.8248 | 0.8183 |

> 生成时间: 2026-05-31 21:04
