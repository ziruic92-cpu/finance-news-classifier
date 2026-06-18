"""
v4 最优配置训练 - 综合所有消融实验的最优方案

配置决策:
  TF-IDF:   ngram(1,2) + max_feat=3000 + sublinear_tf  ← ExpA 证明股市+14.4%
  门控:     MLP单门控 (原始)                            ← ExpB 多头无正向回报
  Loss:     CrossEntropy                                ← Focal 不稳定
  lr_bert:  2e-5                                        ← 5e-6 不如 2e-5
  Label Smoothing: 0.05                                  ← 微正则化, 防过拟合
  分类头:   原始深度(2层)                                ← ExpD 深分类头无增益
"""

import json, csv, time, os, sys
import numpy as np
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from transformers import BertTokenizer
from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HOME"] = str(ROOT / "hf_cache")
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
torch.manual_seed(42)
np.random.seed(42)

NUM_EPOCHS = 12
PATIENCE = 5
BATCH_SIZE = 16
MAX_LEN = 128
LR_BERT = 2e-5
LR_OTHER = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05


@torch.no_grad()
def ev(m, dl, dev):
    m.eval(); ys, ps = [], []
    for ii, mk, tf, y in dl:
        lg = m(ii.to(dev), mk.to(dev), tf.to(dev))
        ps.extend(lg.argmax(-1).cpu().tolist()); ys.extend(y.tolist())
    return np.array(ys), np.array(ps)


print("="*60)
print("  v4 综合最优配置训练")
print("="*60)
print(f"  TF-IDF: ngram(1,2), max_feat=3000, sublinear_tf")
print(f"  门控:   MLP单门控")
print(f"  Loss:   CrossEntropy (label_smoothing=0.05)")
print(f"  lr:     bert=2e-5, other=1e-3")
print("="*60)

tr = load(ROOT / "data/splits/train.jsonl")
va = load(ROOT / "data/splits/val.jsonl")
te = load(ROOT / "data/splits/test.jsonl")

txts = [r["text"] for r in tr]
vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=1, sublinear_tf=True)
vec.fit(txts)
V = len(vec.get_feature_names_out())
print(f"TF-IDF词表: {V} 特征")

tk = BertTokenizer.from_pretrained("bert-base-chinese", local_files_only=True)
ds_tr = FDataset(tr, tk, MAX_LEN, vec)
ds_va = FDataset(va, tk, MAX_LEN, vec)
ds_te = FDataset(te, tk, MAX_LEN, vec)
ld_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True)
ld_va = DataLoader(ds_va, batch_size=BATCH_SIZE)
ld_te = DataLoader(ds_te, batch_size=BATCH_SIZE)

from src.models.bert_fusion import BertTfidfGatedFusion
from src.io_util import FDataset, load
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BertTfidfGatedFusion(tfidf_vocab_size=V, num_classes=8,
                              proj_dim=256, bert_model_name="bert-base-chinese")
model.to(dev)
print(f"参数: {sum(p.numel() for p in model.parameters()):,}")

opt = torch.optim.AdamW([
    {"params": model.bert.parameters(), "lr": LR_BERT},
    {"params": [p for n, p in model.named_parameters() if "bert" not in n], "lr": LR_OTHER},
], weight_decay=WEIGHT_DECAY)

crit = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

best_f1, best_state, bad = -1, None, 0
art_dir = ROOT / "artifacts" / "bert_fusion_v4"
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
        best_ep = ep
    else:
        bad += 1
        if bad >= PATIENCE:
            print(f"  early stop ep{ep}")
            break

model.load_state_dict(best_state)
model.to(dev)

# Save
torch.save(
    {"model_state_dict": {k: v for k, v in best_state.items()},
     "tfidf_vocab_size": V, "proj_dim": 256, "max_len": MAX_LEN,
     "bert_model": "bert-base-chinese"},
    art_dir / "bert_fusion_best.pt",
)
joblib.dump(vec, ROOT / "artifacts" / "preprocess" / "tfidf_vectorizer_v4.joblib")

with open(art_dir / "config.json", "w") as f:
    json.dump({"label_smoothing": LABEL_SMOOTHING, "lr_bert": LR_BERT,
               "best_epoch": best_ep, "best_val_f1": best_f1, "tfidf_features": V}, f)

# Test
yt, yp = ev(model, ld_te, dev)
acc = (yt == yp).mean()
f1m = f1_score(yt, yp, average="macro", zero_division=0)
lb = ["货币", "股市", "外汇", "公司", "国际", "金科", "理财", "其他"]
cm = confusion_matrix(yt, yp).tolist()

print(f"\n{'='*60}")
print(f"  v4 测试结果:")
print(f"  accuracy={acc:.4f}  macro_f1={f1m:.4f}")
rep = classification_report(yt, yp, digits=3, zero_division=0, output_dict=True)
for i, n in enumerate(lb):
    f1 = rep[str(i)]["f1-score"]
    p = rep[str(i)]["precision"]
    r = rep[str(i)]["recall"]
    s = int(rep[str(i)]["support"])
    bar = "█" * int(f1 * 20)
    print(f"    {n:4s}: F1={f1:.3f}  P={p:.3f}  R={r:.3f}  support={s:2d}  {bar}")
print(f"{'='*60}")

result = {"accuracy": acc, "macro_f1": f1m, "confusion_matrix": cm,
          "classification_report": rep, "best_val_f1": best_f1, "best_epoch": best_ep}
with open(art_dir / "metrics_test.json", "w") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)

# Compare with v3
v3_path = ROOT / "artifacts" / "bert_fusion" / "metrics_test.json"
if v3_path.exists():
    v3 = json.loads(v3_path.read_text())
    v3_acc = v3["accuracy"]
    v3_f1 = v3["macro_f1"]
    print(f"\n  v3 对比: acc={v3_acc:.4f}  f1={v3_f1:.4f}")
    print(f"  v4 对比: acc={acc:.4f}  f1={f1m:.4f}")
    print(f"  Δ:      acc={acc-v3_acc:+.4f}  f1={f1m-v3_f1:+.4f}")

    # Per-class comparison
    print(f"\n  各类别对比:")
    for i, n in enumerate(lb):
        v3f1 = v3["classification_report"].get(str(i), {}).get("f1-score", 0)
        v4f1 = rep[str(i)]["f1-score"]
        d = v4f1 - v3f1
        icon = "↑" if d > 0.005 else ("↓" if d < -0.005 else "=")
        print(f"    {n:4s}: {v3f1:.3f} → {v4f1:.3f} {icon} {d:+.3f}")
