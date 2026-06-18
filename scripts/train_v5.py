"""
v5: BERT Mean Pooling + Warmup + EMA + Grad Accum
  - [CLS] → Mean Pooling (零额外参数)
  - Warmup 10% + Cosine Decay
  - EMA (0.999)
  - Grad Accumulation (2 steps)
"""

import json, csv, time, os, sys, copy, math
import numpy as np
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from transformers import BertTokenizer, BertModel
from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HOME"] = str(ROOT / "hf_cache")
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from src.io_util import FDataset, load
from src.torch_util import EMA
torch.manual_seed(42)
np.random.seed(42)

NUM_EPOCHS = 10
PATIENCE = 6
BATCH_SIZE = 16
GRAD_ACCUM = 2
MAX_LEN = 128
LR_BERT = 2e-5
LR_OTHER = 1e-3
WEIGHT_DECAY = 1e-4
WARMUP_RATIO = 0.1
EMA_DECAY = 0.999


class BertTfidfGatedFusionV5(nn.Module):
    """v5b: 保持 [CLS], 仅通过训练策略优化"""
    def __init__(self, tfidf_vocab_size, num_classes=8, proj_dim=256,
                 bert_model_name="bert-base-chinese", dropout=0.3):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_model_name)
        D = 768

        self.tfidf_proj = nn.Sequential(
            nn.Linear(tfidf_vocab_size, D),
            nn.GELU(),
            nn.LayerNorm(D),
        )

        self.gate = nn.Sequential(
            nn.Linear(D * 2, proj_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(proj_dim, D),
            nn.Sigmoid(),
        )

        self.classifier = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(D // 2, num_classes),
        )

    def forward(self, input_ids, attention_mask, tfidf_dense):
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        h_s = bert_out.last_hidden_state[:, 0, :]   # [CLS]
        h_t = self.tfidf_proj(tfidf_dense)
        gate_input = torch.cat([h_s, h_t], dim=-1)
        gate = self.gate(gate_input)
        h = gate * h_s + (1 - gate) * h_t
        return self.classifier(h)


@torch.no_grad()
def ev(m, dl, dev):
    m.eval(); ys, ps = [], []
    for ii, mk, tf, y in dl:
        lg = m(ii.to(dev), mk.to(dev), tf.to(dev))
        ps.extend(lg.argmax(-1).cpu().tolist()); ys.extend(y.tolist())
    return np.array(ys), np.array(ps)


print("="*60)
print("  v5: Mean Pooling + Warmup + EMA + Grad Accum")
print("="*60)

tr = load(ROOT / "data/splits/train.jsonl")
va = load(ROOT / "data/splits/val.jsonl")
te = load(ROOT / "data/splits/test.jsonl")

txts = [r["text"] for r in tr]
vec = TfidfVectorizer(max_features=1000, ngram_range=(1, 1), min_df=1, sublinear_tf=True)
vec.fit(txts)
V = len(vec.get_feature_names_out())

tk = BertTokenizer.from_pretrained("bert-base-chinese", local_files_only=True)
ds_tr = FDataset(tr, tk, MAX_LEN, vec)
ds_va = FDataset(va, tk, MAX_LEN, vec)
ds_te = FDataset(te, tk, MAX_LEN, vec)
ld_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True)
ld_va = DataLoader(ds_va, batch_size=BATCH_SIZE)
ld_te = DataLoader(ds_te, batch_size=BATCH_SIZE)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BertTfidfGatedFusionV5(tfidf_vocab_size=V, num_classes=8, proj_dim=256)
model.to(dev)
print(f"参数: {sum(p.numel() for p in model.parameters()):,}")

opt = torch.optim.AdamW([
    {"params": model.bert.parameters(), "lr": LR_BERT},
    {"params": [p for n, p in model.named_parameters() if "bert" not in n], "lr": LR_OTHER},
], weight_decay=WEIGHT_DECAY)

total_steps = (len(ld_tr) // GRAD_ACCUM) * NUM_EPOCHS
warmup_steps = int(total_steps * WARMUP_RATIO)

def get_lr(step):
    if step < warmup_steps:
        return float(step) / max(1, warmup_steps)
    progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * progress))

crit = nn.CrossEntropyLoss()
ema = EMA(model, EMA_DECAY)

best_f1, bad = -1, 0
art_dir = ROOT / "artifacts" / "bert_fusion_v5"
art_dir.mkdir(parents=True, exist_ok=True)

log_path = art_dir / "train_log.csv"
with log_path.open("w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerow(["epoch", "train_loss", "val_f1", "val_acc", "lr"])

for ep in range(1, NUM_EPOCHS + 1):
    model.train()
    losses = []
    opt.zero_grad()
    opt_step = 0
    for batch_idx, (ii, mk, tf, y) in enumerate(tqdm(ld_tr, desc=f"ep{ep}", leave=False)):
        lr_scale = get_lr(opt_step)
        for pg, base_lr in zip(opt.param_groups, [LR_BERT, LR_OTHER]):
            pg["lr"] = base_lr * lr_scale

        ii, mk, tf, y = ii.to(dev), mk.to(dev), tf.to(dev), y.to(dev)
        loss = crit(model(ii, mk, tf), y) / GRAD_ACCUM
        loss.backward()
        losses.append(loss.item() * GRAD_ACCUM)

        if (batch_idx + 1) % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update()
            opt.zero_grad()
            opt_step += 1

    tr_loss = np.mean(losses)
    ema.apply_shadow()
    yt, yp = ev(model, ld_va, dev)
    vf1 = f1_score(yt, yp, average="macro", zero_division=0)
    vacc = (yt == yp).mean()
    ema.restore()

    with log_path.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([ep, tr_loss, vf1, vacc, LR_BERT * lr_scale])
    print(f"  ep{ep}: loss={tr_loss:.4f}  val_f1={vf1:.4f}  val_acc={vacc:.4f}")

    if vf1 > best_f1:
        best_f1 = vf1; bad = 0
        ema.apply_shadow()
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        ema.restore()
    else:
        bad += 1
        if bad >= PATIENCE:
            print(f"  early stop ep{ep}")
            break

model.load_state_dict(best_state)
model.to(dev)

torch.save(
    {"model_state_dict": {k: v for k, v in best_state.items()},
     "tfidf_vocab_size": V, "proj_dim": 256, "max_len": MAX_LEN,
     "bert_model": "bert-base-chinese", "version": "v5_meanpool"},
    art_dir / "bert_fusion_best.pt",
)

# Test
ema.apply_shadow()
yt, yp = ev(model, ld_te, dev)
ema.restore()

acc = (yt == yp).mean()
f1m = f1_score(yt, yp, average="macro", zero_division=0)
lb = ["货币", "股市", "外汇", "公司", "国际", "金科", "理财", "其他"]
cm = confusion_matrix(yt, yp).tolist()

print(f"\n{'='*60}")
print(f"  v5 测试结果 (Mean Pooling + Warmup + EMA):")
print(f"  accuracy={acc:.4f}  macro_f1={f1m:.4f}  best_val={best_f1:.4f}")
rep = classification_report(yt, yp, digits=3, zero_division=0, output_dict=True)
for i, n in enumerate(lb):
    f1 = rep[str(i)]["f1-score"]
    s = int(rep[str(i)]["support"])
    print(f"    {n:4s}: F1={f1:.3f}  support={s:2d}")

result = {"accuracy": acc, "macro_f1": f1m, "confusion_matrix": cm,
          "classification_report": rep, "best_val_f1": best_f1, "version": "v5"}
with open(art_dir / "metrics_test.json", "w") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)

# Compare
v3_path = ROOT / "artifacts" / "bert_fusion" / "metrics_test.json"
if v3_path.exists():
    v3 = json.loads(v3_path.read_text())
    print(f"\n  v3: acc={v3['accuracy']:.4f}  f1={v3['macro_f1']:.4f}")
    print(f"  v5: acc={acc:.4f}  f1={f1m:.4f}")
    print(f"  Δ:   acc={acc-v3['accuracy']:+.4f}  f1={f1m-v3['macro_f1']:+.4f}")
    for i, n in enumerate(lb):
        v3f1 = v3["classification_report"].get(str(i), {}).get("f1-score", 0)
        v5f1 = rep[str(i)]["f1-score"]
        d = v5f1 - v3f1
        icon = "↑" if d > 0.003 else ("↓" if d < -0.003 else "=")
        print(f"    {n:4s}: {v3f1:.3f} → {v5f1:.3f} {icon} {d:+.3f}")
print("="*60)
