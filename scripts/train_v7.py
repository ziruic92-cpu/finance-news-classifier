"""v7: 训练 - 关键词重标注数据 + 类别权重平衡"""

import json, csv, os, sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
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

NUM_EPOCHS = 15
PATIENCE = 5
BATCH_SIZE = 32
MAX_LEN = 128
LR_BERT = 2e-5
LR_OTHER = 1e-3
WEIGHT_DECAY = 1e-4

LBS = ["货币", "股市", "外汇", "公司", "国际", "金科", "理财", "其他"]


@torch.no_grad()
def ev(m, dl, dev):
    m.eval(); ys, ps = [], []
    for ii, mk, tf, y in dl:
        lg = m(ii.to(dev), mk.to(dev), tf.to(dev))
        ps.extend(lg.argmax(-1).cpu().tolist()); ys.extend(y.tolist())
    return np.array(ys), np.array(ps)


print("="*60)
print("  v7: 关键词重标注数据 + 类别权重平衡")
print("="*60)

SPLITS_DIR = ROOT / "data" / "splits_v7"
tr = load(SPLITS_DIR / "train.jsonl")
va = load(SPLITS_DIR / "val.jsonl")
te = load(SPLITS_DIR / "test.jsonl")

print(f"  数据: train={len(tr)} val={len(va)} test={len(te)}")

for name, data in [("train", tr), ("val", va), ("test", te)]:
    lbl = Counter(r["label"] for r in data)
    print(f"  {name}: {' '.join(f'{LBS[k]}:{v}' for k,v in sorted(lbl.items()))}")

# Build TF-IDF
txts = [r["text"] for r in tr]
vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=1, sublinear_tf=True)
vec.fit(txts)
V = len(vec.get_feature_names_out())
print(f"\n  TF-IDF: {V} 特征 (ngram(1,2), max=3000)")

# Compute class weights
train_labels = [r["label"] for r in tr]
class_weights = compute_class_weight("balanced", classes=np.arange(8), y=train_labels)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
print(f"  类别权重: {dict(zip(LBS, np.round(class_weights, 3)))}")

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

class_weights_tensor = class_weights_tensor.to(dev)
crit = nn.CrossEntropyLoss(weight=class_weights_tensor)

best_f1, bad = -1, 0
art_dir = ROOT / "artifacts" / "bert_fusion_v7"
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
        print(f"    * best val_f1={vf1:.4f}")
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

print(f"\n{'='*60}")
print(f"  v7 测试结果 (关键词重标注 + 类别权重):")
print(f"  accuracy={acc:.4f}  macro_f1={f1m:.4f}")
print(f"  (训练集: {len(tr)} 条, 验证集: {len(va)} 条, 测试集: {len(te)} 条)")
rep = classification_report(yt, yp, digits=3, zero_division=0, output_dict=True)
for i, n in enumerate(LBS):
    f1 = rep[str(i)]["f1-score"]
    p = rep[str(i)]["precision"]
    r = rep[str(i)]["recall"]
    s = int(rep[str(i)]["support"])
    print(f"    {n:4s}: F1={f1:.3f}  P={p:.3f}  R={r:.3f}  support={s:2d}")

# Save model
torch.save(best_state, art_dir / "best_model.pt")

# Save metrics
metrics = {
    "accuracy": float(acc),
    "macro_f1": float(f1m),
    "classification_report": rep,
    "train_size": len(tr),
    "val_size": len(va),
    "test_size": len(te),
}
(art_dir / "metrics_test.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

# ---- Cross-test on v3 original test set ----
print(f"\n{'='*60}")
print(f"  交叉验证: v7 模型 → v3 原始测试集")
print(f"{'='*60}")

v3_test_path = ROOT / "data" / "splits" / "test.jsonl"
if v3_test_path.exists():
    v3_test_raw = load(v3_test_path)
    # Use v3 test as-is (includes template data) for fair comparison
    ds_v3te = FDataset(v3_test_raw, tk, MAX_LEN, vec)
    ld_v3te = DataLoader(ds_v3te, batch_size=BATCH_SIZE)
    yt3, yp3 = ev(model, ld_v3te, dev)
    acc3 = (yt3 == yp3).mean()
    f1m3 = f1_score(yt3, yp3, average="macro", zero_division=0)
    rep3 = classification_report(yt3, yp3, digits=3, zero_division=0, output_dict=True)

    print(f"  v7→v3_test: accuracy={acc3:.4f}  macro_f1={f1m3:.4f}  (共{len(v3_test_raw)}条)")
    for i, n in enumerate(LBS):
        f1 = rep3[str(i)]["f1-score"]
        p = rep3[str(i)]["precision"]
        r = rep3[str(i)]["recall"]
        s = int(rep3[str(i)]["support"])
        print(f"    {n:4s}: F1={f1:.3f}  P={p:.3f}  R={r:.3f}  support={s:2d}")

    (art_dir / "metrics_cross_test_v3.json").write_text(
        json.dumps({"accuracy": float(acc3), "macro_f1": float(f1m3),
                     "classification_report": rep3}, ensure_ascii=False, indent=2),
        encoding="utf-8")

# Compare with v3
v3_path = ROOT / "artifacts" / "bert_fusion" / "metrics_test.json"
if v3_path.exists():
    v3 = json.loads(v3_path.read_text())
    print(f"\n  v3: acc={v3['accuracy']:.4f}  f1={v3['macro_f1']:.4f}  (含模板数据)")
    print(f"  v7(own): acc={acc:.4f}  f1={f1m:.4f}  (关键词重标注)")
    if v3_test_path.exists():
        print(f"  v7(v3test): acc={acc3:.4f}  f1={f1m3:.4f}  (v3原始测试集)")
        print(f"  Δ(v3test): acc={acc3-v3['accuracy']:+.4f}  f1={f1m3-v3['macro_f1']:+.4f}")

print("="*60)
