"""v8: 混合策略 - v3数据基础 + 高置信度关键词新数据 + 改进训练"""

import json, csv, os, sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, classification_report
from transformers import BertTokenizer, BertModel
from pathlib import Path
from tqdm import tqdm
from collections import Counter
import math
import random

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HOME"] = str(ROOT / "hf_cache")
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from src.io_util import FDataset, load
from src.models.bert_fusion_v2 import BertTfidfSimpleGatedFusion as BertTfidfGatedFusion
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

NUM_EPOCHS = 20
PATIENCE = 7
BATCH_SIZE = 32
MAX_LEN = 128
LR_BERT = 2e-5
LR_OTHER = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05

LBS = ["货币", "股市", "外汇", "公司", "国际", "金科", "理财", "其他"]

KEYWORD_RULES = {
    0: ["央行", "降息", "MLF", "SLF", "存款准备金", "货币政策", "逆回购", "利率走廊",
        "加息", "利率", "存款准备金率", "公开市场", "LPR", "PSL", "中期借贷", "信贷", "社融"],
    1: ["A股", "沪指", "深指", "创业板", "涨停", "跌停", "板块", "收盘", "开盘",
        "成交量", "北向资金", "沪股通", "深成指", "沪深", "科创板", "上证", "个股"],
    2: ["人民币", "美元", "汇率", "外汇", "离岸", "在岸", "贬值", "升值",
        "中间价", "汇市", "日元", "英镑", "欧元兑", "美元兑"],
    3: ["财报", "净利润", "营收", "业绩", "年报", "季报", "同比增长", "同比下降",
        "扭亏", "预增", "预减", "分红", "回购", "毛利率", "营业收入", "归母净利"],
    4: ["美联储", "美债", "美股", "欧央行", "日本央行", "道指", "纳指", "标普",
        "华尔街", "新兴市场", "贸易战", "关税", "IMF", "世界银行", "G20", "非农"],
    5: ["区块链", "数字货币", "支付", "金融科技", "数字人民币", "FinTech",
        "第三方支付", "移动支付", "刷脸支付", "网贷", "量化交易"],
    6: ["基金净值", "ETF", "混合", "债券", "理财", "保险", "年金", "黄金",
        "基金", "理财产品", "收益率", "货币基金", "指数基金", "定投", "净值"],
}

class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, eps=0.1, reduction="mean"):
        super().__init__()
        self.eps = eps
        self.reduction = reduction
    def forward(self, preds, target):
        n = preds.size(-1)
        log_preds = torch.log_softmax(preds, dim=-1)
        loss = -log_preds.sum(dim=-1)
        nll = nn.functional.nll_loss(log_preds, target, reduction=self.reduction)
        return (1 - self.eps) * nll + self.eps * loss.mean() if self.reduction == "mean" else (1 - self.eps) * nll + self.eps * loss / n


def kw_confidence(text):
    """返回 (label, confidence_score) 或者 None"""
    text_lower = text.lower()
    scores = {}
    for label, keywords in KEYWORD_RULES.items():
        score = sum(1 for kw in keywords if kw.lower() in text_lower)
        if score >= 2:  # 至少命中2个关键词
            scores[label] = score
    if scores:
        best_label = max(scores, key=scores.get)
        return best_label, scores[best_label]
    return None


def cosine_annealing_with_warmup(optimizer, step, warmup_steps, total_steps, lr_bert, lr_other):
    if step < warmup_steps:
        scale = step / max(1, warmup_steps)
    else:
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        scale = 0.5 * (1 + math.cos(math.pi * progress))
    for param_group in optimizer.param_groups:
        base_lr = param_group.get("base_lr", param_group["lr"])
        param_group["lr"] = base_lr * scale


@torch.no_grad()
def evaluate(model, dl, dev):
    model.eval(); ys, ps = [], []
    for ii, mk, tf, y in dl:
        lg = model(ii.to(dev), mk.to(dev), tf.to(dev))
        ps.extend(lg.argmax(-1).cpu().tolist()); ys.extend(y.tolist())
    return np.array(ys), np.array(ps)


print("="*60)
print("  v8: v3数据基础 + 高置信度新数据 + LabelSmoothing + CosAnnealing")
print("="*60)

# ---- Step 1: 加载 v3 原始数据 ----
tr_v3 = load(ROOT / "data" / "splits" / "train.jsonl")
va_v3 = load(ROOT / "data" / "splits" / "val.jsonl")
te_v3 = load(ROOT / "data" / "splits" / "test.jsonl")
print(f"  v3 原始: train={len(tr_v3)} val={len(va_v3)} test={len(te_v3)}")

# ---- Step 2: 高置信度关键词标注新数据 ----
v7_path = ROOT / "data" / "v2.0" / "raw" / "batch_crawled_v7.jsonl"
v7b_path = ROOT / "data" / "v2.0" / "raw" / "batch_crawled_v7b.jsonl"

new_data = []
existing_texts = {r["text"] for r in tr_v3 + va_v3 + te_v3}

for path in [v7_path, v7b_path]:
    if not path.exists():
        continue
    raw = load(path)
    for r in raw:
        text = r.get("text", r.get("title", ""))
        if len(text) < 6 or text in existing_texts:
            continue
        result = kw_confidence(text)
        if result is not None:
            label, conf = result
            new_data.append({"text": text, "label": label, "source": f"kw_highconf_{conf}"})
            existing_texts.add(text)

print(f"  高置信度新数据: {len(new_data)} 条 (≥2关键词命中)")
new_cls = Counter(r["label"] for r in new_data)
for k in sorted(new_cls.keys()):
    print(f"    {LBS[k]:4s}: {new_cls[k]:4d}")

# ---- Step 3: 合并训练数据 ----
tr_combined = tr_v3 + new_data
random.shuffle(tr_combined)
print(f"\n  合并训练集: {len(tr_combined)} 条 (v3:{len(tr_v3)} + new:{len(new_data)})")

# 验证集和测试集保持 v3 原始不变（公平对比）
va = va_v3
te = te_v3

for name, data in [("train", tr_combined), ("val", va), ("test", te)]:
    lbl = Counter(r["label"] for r in data)
    print(f"  {name}: {' '.join(f'{LBS[k]}:{v}' for k,v in sorted(lbl.items()))}")

# ---- Step 4: Build TF-IDF ----
txts = [r["text"] for r in tr_combined]
vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=1, sublinear_tf=True)
vec.fit(txts)
V = len(vec.get_feature_names_out())
print(f"\n  TF-IDF: {V} 特征")

tk = BertTokenizer.from_pretrained("bert-base-chinese", local_files_only=True)
ds_tr = FDataset(tr_combined, tk, MAX_LEN, vec)
ds_va = FDataset(va, tk, MAX_LEN, vec)
ds_te = FDataset(te, tk, MAX_LEN, vec)
ld_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True)
ld_va = DataLoader(ds_va, batch_size=BATCH_SIZE)
ld_te = DataLoader(ds_te, batch_size=BATCH_SIZE)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BertTfidfGatedFusion(tfidf_vocab_size=V, num_classes=8, proj_dim=256)
model.to(dev)

opt = torch.optim.AdamW([
    {"params": model.bert.parameters(), "lr": LR_BERT},
    {"params": [p for n, p in model.named_parameters() if "bert" not in n], "lr": LR_OTHER},
], weight_decay=WEIGHT_DECAY)
for pg in opt.param_groups:
    pg["base_lr"] = pg["lr"]

crit = LabelSmoothingCrossEntropy(eps=LABEL_SMOOTHING)

total_steps = len(ld_tr) * NUM_EPOCHS
warmup_steps = len(ld_tr)
print(f"  总步数: {total_steps}, warmup: {warmup_steps}")

best_f1, bad = -1, 0
global_step = 0
art_dir = ROOT / "artifacts" / "bert_fusion_v8"
art_dir.mkdir(parents=True, exist_ok=True)

log_path = art_dir / "train_log.csv"
with log_path.open("w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerow(["epoch", "train_loss", "val_f1", "val_acc"])

for ep in range(1, NUM_EPOCHS + 1):
    model.train()
    losses = []
    for ii, mk, tf, y in tqdm(ld_tr, desc=f"ep{ep}", leave=False):
        cosine_annealing_with_warmup(opt, global_step, warmup_steps, total_steps, LR_BERT, LR_OTHER)
        global_step += 1

        ii, mk, tf, y = ii.to(dev), mk.to(dev), tf.to(dev), y.to(dev)
        opt.zero_grad()
        loss = crit(model(ii, mk, tf), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())

    tr_loss = np.mean(losses)
    yt, yp = evaluate(model, ld_va, dev)
    vf1 = f1_score(yt, yp, average="macro", zero_division=0)
    vacc = (yt == yp).mean()
    cur_lr = opt.param_groups[0]["lr"]

    with log_path.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([ep, tr_loss, vf1, vacc])
    print(f"  ep{ep}: loss={tr_loss:.4f}  val_f1={vf1:.4f}  val_acc={vacc:.4f}  lr={cur_lr:.2e}")

    if vf1 > best_f1:
        best_f1 = vf1; bad = 0
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"    * best val_f1={vf1:.4f}")
    else:
        bad += 1
        if bad >= PATIENCE:
            print(f"  early stop ep{ep}")
            break

model.load_state_dict(best_state)
model.to(dev)

# ---- Test on v3 original test set (FAIR comparison) ----
print(f"\n{'='*60}")
print(f"  v8 最终测试 (v3原始测试集, 公平对比)")
print(f"{'='*60}")

yt, yp = evaluate(model, ld_te, dev)
acc = (yt == yp).mean()
f1m = f1_score(yt, yp, average="macro", zero_division=0)
rep = classification_report(yt, yp, digits=3, zero_division=0, output_dict=True)

print(f"  accuracy={acc:.4f}  macro_f1={f1m:.4f}")
for i, n in enumerate(LBS):
    f1 = rep[str(i)]["f1-score"]
    p = rep[str(i)]["precision"]
    r = rep[str(i)]["recall"]
    s = int(rep[str(i)]["support"])
    print(f"    {n:4s}: F1={f1:.3f}  P={p:.3f}  R={r:.3f}  support={s:2d}")

# Save
torch.save(best_state, art_dir / "best_model.pt")
metrics = {"accuracy": float(acc), "macro_f1": float(f1m),
           "classification_report": rep, "train_size": len(tr_combined),
           "val_size": len(va), "test_size": len(te)}
(art_dir / "metrics_test.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

# Compare
v3_path = ROOT / "artifacts" / "bert_fusion" / "metrics_test.json"
if v3_path.exists():
    v3 = json.loads(v3_path.read_text())
    print(f"\n  v3: acc={v3['accuracy']:.4f}  f1={v3['macro_f1']:.4f}  (1150条训练)")
    print(f"  v8: acc={acc:.4f}  f1={f1m:.4f}  ({len(tr_combined)}条训练)")
    print(f"  Δ:   acc={acc-v3['accuracy']:+.4f}  f1={f1m-v3['macro_f1']:+.4f}")
    for i, n in enumerate(LBS):
        v3f1 = v3["classification_report"].get(str(i), {}).get("f1-score", 0)
        v8f1 = rep[str(i)]["f1-score"]
        d = v8f1 - v3f1
        icon = "↑" if d > 0.01 else ("↓" if d < -0.01 else "=")
        print(f"    {n:4s}: {v3f1:.3f} → {v8f1:.3f} {icon} {d:+.3f}")

print("="*60)
