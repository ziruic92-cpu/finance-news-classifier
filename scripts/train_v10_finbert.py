"""v10: FinBERT2 金融领域预训练模型 — 突破 v3 天花板

注意：本脚本需要 GPU 训练 FinBERT 基线，当前 artifacts/bert_fusion_v10_finbert/ 下无训练产物。
如需运行，请确保已安装 finbert 或 transformers 中有相应的 Chinese FinBERT 模型。
"""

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.io_util import FDataset, load
from src.models.bert_fusion_v2 import BertTfidfSimpleGatedFusion as BertTfidfGatedFusion

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = str(ROOT / "hf_cache")
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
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

FINBERT_MODEL = "valuesimplex-ai-lab/FinBERT2-base"


@torch.no_grad()
def evaluate(model, dl, dev):
    model.eval(); ys, ps = [], []
    for ii, mk, tf, y in dl:
        lg = model(ii.to(dev), mk.to(dev), tf.to(dev))
        ps.extend(lg.argmax(-1).cpu().tolist()); ys.extend(y.tolist())
    return np.array(ys), np.array(ps)


print("=" * 60)
print(f"  v10: FinBERT2 ({FINBERT_MODEL})")
print("=" * 60)

tr = load(ROOT / "data" / "splits" / "train.jsonl")
va = load(ROOT / "data" / "splits" / "val.jsonl")
te = load(ROOT / "data" / "splits" / "test.jsonl")

print(f"  数据: train={len(tr)} val={len(va)} test={len(te)}")
for name, data in [("train", tr), ("val", va), ("test", te)]:
    lbl = Counter(r["label"] for r in data)
    print(f"  {name}: {' '.join(f'{LBS[k]}:{v}' for k,v in sorted(lbl.items()))}")

txts = [r["text"] for r in tr]
vec = TfidfVectorizer(max_features=1000, ngram_range=(1, 1), min_df=1, sublinear_tf=True)
vec.fit(txts)
V = len(vec.get_feature_names_out())
print(f"\n  TF-IDF: {V} 特征")

print(f"\n  下载 FinBERT2 模型 (首次约500MB)...")
tk = BertTokenizer.from_pretrained(FINBERT_MODEL)

ds_tr = FDataset(tr, tk, MAX_LEN, vec)
ds_va = FDataset(va, tk, MAX_LEN, vec)
ds_te = FDataset(te, tk, MAX_LEN, vec)
ld_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True)
ld_va = DataLoader(ds_va, batch_size=BATCH_SIZE)
ld_te = DataLoader(ds_te, batch_size=BATCH_SIZE)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"  设备: {dev}")

model = BertTfidfGatedFusion(tfidf_vocab_size=V, num_classes=8, proj_dim=256, bert_model_name=FINBERT_MODEL)
model.to(dev)

opt = torch.optim.AdamW([
    {"params": model.bert.parameters(), "lr": LR_BERT},
    {"params": [p for n, p in model.named_parameters() if "bert" not in n], "lr": LR_OTHER},
], weight_decay=WEIGHT_DECAY)

crit = nn.CrossEntropyLoss()

best_f1, bad = -1, 0
art_dir = ROOT / "artifacts" / "bert_fusion_v10"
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
    yt, yp = evaluate(model, ld_va, dev)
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

yt, yp = evaluate(model, ld_te, dev)
acc = (yt == yp).mean()
f1m = f1_score(yt, yp, average="macro", zero_division=0)
rep = classification_report(yt, yp, digits=3, zero_division=0, output_dict=True)

print(f"\n{'='*60}")
print(f"  v10 FinBERT2 测试结果:")
print(f"  accuracy={acc:.4f}  macro_f1={f1m:.4f}")
for i, n in enumerate(LBS):
    f1 = rep[str(i)]["f1-score"]
    p = rep[str(i)]["precision"]
    r = rep[str(i)]["recall"]
    s = int(rep[str(i)]["support"])
    print(f"    {n:4s}: F1={f1:.3f}  P={p:.3f}  R={r:.3f}  support={s:2d}")

torch.save({"model_state_dict": best_state, "tfidf_vocab_size": V, "proj_dim": 256, "max_len": MAX_LEN, "bert_model": FINBERT_MODEL}, art_dir / "best_model.pt")

metrics = {"accuracy": float(acc), "macro_f1": float(f1m), "classification_report": rep, "bert_model": FINBERT_MODEL}
(art_dir / "metrics_test.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

v3_path = ROOT / "artifacts" / "bert_fusion" / "metrics_test.json"
if v3_path.exists():
    v3 = json.loads(v3_path.read_text())
    print(f"\n  v3  (BERT-base-chinese): acc={v3['accuracy']:.4f}  f1={v3['macro_f1']:.4f}")
    print(f"  v10 (FinBERT2)         : acc={acc:.4f}  f1={f1m:.4f}")
    print(f"  Δ:                       acc={acc-v3['accuracy']:+.4f}  f1={f1m-v3['macro_f1']:+.4f}")
    for i, n in enumerate(LBS):
        v3f1 = v3["classification_report"].get(str(i), {}).get("f1-score", 0)
        v10f1 = rep[str(i)]["f1-score"]
        d = v10f1 - v3f1
        icon = "↑" if d > 0.01 else ("↓" if d < -0.01 else "=")
        print(f"    {n:4s}: {v3f1:.3f} → {v10f1:.3f} {icon} {d:+.3f}")

print("=" * 60)
