"""v6: 只用高质量数据重训 - 剔除所有模板生成数据"""

import json, csv, time, os, sys
import numpy as np
import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from transformers import BertTokenizer, BertModel
from pathlib import Path
from tqdm import tqdm
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HOME"] = str(ROOT / "hf_cache")
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from src.io_util import FDataset, load
from src.models.bert_fusion_v2 import BertTfidfSimpleGatedFusion as BertTfidfGatedFusion
torch.manual_seed(42)
np.random.seed(42)

NUM_EPOCHS = 12
PATIENCE = 5
BATCH_SIZE = 16
MAX_LEN = 128
LR_BERT = 2e-5
LR_OTHER = 1e-3
WEIGHT_DECAY = 1e-4

QUALITY_SOURCES = {
    "crawled", "crawled_raw", "crawled_v2", "crawled_keyword",
    "real_stock_sample", "real_forex_sample", "real_other_sample",
    "augmented_synonym", "disambig_refined",
}
BAD_SOURCES = {"augmented_template", "augmented", "generated"}


@torch.no_grad()
def ev(m, dl, dev):
    m.eval(); ys, ps = [], []
    for ii, mk, tf, y in dl:
        lg = m(ii.to(dev), mk.to(dev), tf.to(dev))
        ps.extend(lg.argmax(-1).cpu().tolist()); ys.extend(y.tolist())
    return np.array(ys), np.array(ps)


print("="*60)
print("  v6: 剔除模板数据, 只用高质量样本训练")
print("="*60)

# Load v3 splits
tr_raw = load(ROOT / "data/splits/train.jsonl")
va_raw = load(ROOT / "data/splits/val.jsonl")
te_raw = load(ROOT / "data/splits/test.jsonl")

# Filter: keep only quality sources
tr = [r for r in tr_raw if r.get("source", "") in QUALITY_SOURCES]
va = [r for r in va_raw if r.get("source", "") in QUALITY_SOURCES]
te = [r for r in te_raw if r.get("source", "") in QUALITY_SOURCES]

print(f"  过滤前: train={len(tr_raw)} val={len(va_raw)} test={len(te_raw)}")
print(f"  过滤后: train={len(tr)} val={len(va)} test={len(te)}")
print(f"  剔除: train={len(tr_raw)-len(tr)} val={len(va_raw)-len(va)} test={len(te_raw)-len(te)}")

# Show distribution
for name, data in [("train", tr), ("val", va), ("test", te)]:
    src = Counter(r.get("source", "?") for r in data)
    lbl = Counter(r["label"] for r in data)
    lbn = ["货币","股市","外汇","公司","国际","金科","理财","其他"]
    print(f"  {name}: {len(data)}条")
    print(f"    来源: {dict(src)}")
    print(f"    标签: {' '.join(f'{lbn[k]}:{v}' for k,v in sorted(lbl.items()))}")

if len(tr) < 200:
    print("  ⚠️  训练数据太少, 无法训练!")
    sys.exit(1)

# Build TF-IDF
txts = [r["text"] for r in tr]
vec = TfidfVectorizer(max_features=1000, ngram_range=(1, 1), min_df=1, sublinear_tf=True)
vec.fit(txts)
V = len(vec.get_feature_names_out())
print(f"\n  TF-IDF: {V} 特征")

tk = BertTokenizer.from_pretrained("bert-base-chinese", local_files_only=True)
ds_tr = FDataset(tr, tk, MAX_LEN, vec)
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
crit = nn.CrossEntropyLoss()

best_f1, bad = -1, 0
art_dir = ROOT / "artifacts" / "bert_fusion_v6"
art_dir.mkdir(parents=True, exist_ok=True)

log_path = art_dir / "train_log.csv"
with log_path.open("w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerow(["epoch", "train_loss", "val_f1", "val_acc"])

for ep in range(1, NUM_EPOCHS + 1):
    model.train()
    losses = []
    for ii, mk, tf, y in tqdm(ld_tr, desc=f"ep{ep}", leave=False):
        ii, mk, tf, y = ii.to(dev), mk.to(dev), tf.to(dev), y.to(dev)
        opt.zero_grad()
        loss = crit(model(ii, mk, tf), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())

    tr_loss = np.mean(losses)
    yt, yp = ev(model, ld_va, dev)
    vf1 = f1_score(yt, yp, average="macro", zero_division=0)
    vacc = (yt == yp).mean()

    with log_path.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([ep, tr_loss, vf1, vacc])
    print(f"  ep{ep}: loss={tr_loss:.4f}  val_f1={vf1:.4f}  val_acc={vacc:.4f}")

    if vf1 > best_f1:
        best_f1 = vf1; bad = 0
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= PATIENCE:
            print(f"  early stop ep{ep}")
            break

model.load_state_dict(best_state)
model.to(dev)

# Test
yt, yp = ev(model, ld_te, dev)
acc = (yt == yp).mean()
f1m = f1_score(yt, yp, average="macro", zero_division=0)
lb = ["货币", "股市", "外汇", "公司", "国际", "金科", "理财", "其他"]

print(f"\n{'='*60}")
print(f"  v6 测试结果 (仅高质量数据):")
print(f"  accuracy={acc:.4f}  macro_f1={f1m:.4f}")
rep = classification_report(yt, yp, digits=3, zero_division=0, output_dict=True)
for i, n in enumerate(lb):
    f1 = rep[str(i)]["f1-score"]
    s = int(rep[str(i)]["support"])
    print(f"    {n:4s}: F1={f1:.3f}  support={s:2d}")

# Compare
v3_path = ROOT / "artifacts" / "bert_fusion" / "metrics_test.json"
if v3_path.exists():
    v3 = json.loads(v3_path.read_text())
    print(f"\n  v3: acc={v3['accuracy']:.4f}  f1={v3['macro_f1']:.4f}  (含54%模板数据)")
    print(f"  v6: acc={acc:.4f}  f1={f1m:.4f}  (纯高质量数据)")
    print(f"  Δ:   acc={acc-v3['accuracy']:+.4f}  f1={f1m-v3['macro_f1']:+.4f}")
    for i, n in enumerate(lb):
        v3f1 = v3["classification_report"].get(str(i), {}).get("f1-score", 0)
        v6f1 = rep[str(i)]["f1-score"]
        d = v6f1 - v3f1
        icon = "↑" if d > 0.005 else ("↓" if d < -0.005 else "=")
        print(f"    {n:4s}: {v3f1:.3f} → {v6f1:.3f} {icon} {d:+.3f}")

print("="*60)
