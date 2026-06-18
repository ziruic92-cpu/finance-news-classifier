"""v9: 半监督自训练 - v3模型伪标注新数据 + 置信度过滤 + 类别均衡 + 重新训练"""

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
from collections import Counter, defaultdict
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
PSEUDO_CONFIDENCE = 0.9
PSEUDO_MAX_PER_CLASS = 80

LBS = ["货币", "股市", "外汇", "公司", "国际", "金科", "理财", "其他"]


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, eps=0.1, reduction="mean"):
        super().__init__()
        self.eps = eps
        self.reduction = reduction
    def forward(self, preds, target):
        log_preds = torch.log_softmax(preds, dim=-1)
        loss = -log_preds.sum(dim=-1)
        nll = nn.functional.nll_loss(log_preds, target, reduction=self.reduction)
        return (1 - self.eps) * nll + self.eps * loss.mean() if self.reduction == "mean" else (1 - self.eps) * nll + self.eps * loss / preds.size(-1)


@torch.no_grad()
def predict_probs(model, dl, dev):
    model.eval()
    all_probs = []
    for ii, mk, tf, _ in dl:
        lg = model(ii.to(dev), mk.to(dev), tf.to(dev))
        all_probs.append(torch.softmax(lg, dim=-1).cpu())
    return torch.cat(all_probs, dim=0)


@torch.no_grad()
def evaluate(model, dl, dev):
    model.eval(); ys, ps = [], []
    for ii, mk, tf, y in dl:
        lg = model(ii.to(dev), mk.to(dev), tf.to(dev))
        ps.extend(lg.argmax(-1).cpu().tolist()); ys.extend(y.tolist())
    return np.array(ys), np.array(ps)


def main():
    print("=" * 60)
    print("  v9: 半监督自训练 (Self-Training)")
    print("=" * 60)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Phase 1: 加载 v3 模型和原始数据 ----
    print("\n[Phase 1] 加载 v3 基线模型...")
    tr_v3 = load(ROOT / "data" / "splits" / "train.jsonl")
    va_v3 = load(ROOT / "data" / "splits" / "val.jsonl")
    te_v3 = load(ROOT / "data" / "splits" / "test.jsonl")

    txts_v3 = [r["text"] for r in tr_v3]
    vec = TfidfVectorizer(max_features=1000, ngram_range=(1, 1), min_df=1, sublinear_tf=True)
    vec.fit(txts_v3)
    V = len(vec.get_feature_names_out())
    print(f"  TF-IDF: {V} 特征")

    tk = BertTokenizer.from_pretrained("bert-base-chinese", local_files_only=True)

    v3_model = BertTfidfGatedFusion(tfidf_vocab_size=V, num_classes=8, proj_dim=256)
    v3_ckpt = torch.load(ROOT / "artifacts" / "bert_fusion" / "bert_fusion_best.pt", map_location="cpu")
    v3_model.load_state_dict(v3_ckpt["model_state_dict"])
    v3_model.to(dev)
    v3_model.eval()
    print(f"  v3 基线模型加载成功")

    # ---- Phase 2: 伪标注新爬取数据 ----
    print("\n[Phase 2] 伪标注新爬取数据...")
    v7_path = ROOT / "data" / "v2.0" / "raw" / "batch_crawled_v7.jsonl"
    v7b_path = ROOT / "data" / "v2.0" / "raw" / "batch_crawled_v7b.jsonl"

    existing_texts = {r["text"] for r in tr_v3 + va_v3 + te_v3}
    unlabeled = []

    for path in [v7_path, v7b_path]:
        if not path.exists():
            continue
        raw = load(path)
        for r in raw:
            text = r.get("text", r.get("title", ""))
            if len(text) < 6 or text in existing_texts:
                continue
            unlabeled.append({"text": text})
            existing_texts.add(text)

    print(f"  未标注新数据: {len(unlabeled)} 条")

    # 预测 - 用临时标签
    for r in unlabeled:
        r["label"] = 0
    ds_ul = FDataset(unlabeled, tk, MAX_LEN, vec)
    ld_ul = DataLoader(ds_ul, batch_size=BATCH_SIZE)
    probs = predict_probs(v3_model, ld_ul, dev)
    confidences, preds = probs.max(dim=-1)
    print(f"  预测完成, 置信度分布:")
    for th in [0.9, 0.95, 0.99]:
        n = (confidences > th).sum().item()
        print(f"    >{th:.2f}: {n} 条")

    # 筛选高置信度 + 类别均衡
    candidates = defaultdict(list)
    for i, (conf, pred) in enumerate(zip(confidences.tolist(), preds.tolist())):
        if conf > PSEUDO_CONFIDENCE:
            candidates[pred].append((conf, unlabeled[i]["text"]))

    pseudo_labeled = []
    print(f"\n  高置信度伪标注 (>{PSEUDO_CONFIDENCE}, 每类≤{PSEUDO_MAX_PER_CLASS}):")
    for cls_id in range(8):
        items = sorted(candidates[cls_id], key=lambda x: -x[0])
        selected = items[:PSEUDO_MAX_PER_CLASS]
        for conf, text in selected:
            pseudo_labeled.append({"text": text, "label": cls_id, "source": f"pseudo_conf{conf:.3f}"})
        print(f"    {LBS[cls_id]:4s}: {len(selected):4d} 条 (from {len(items)})")

    print(f"  伪标注总计: {len(pseudo_labeled)} 条")

    # ---- Phase 3: 合并训练数据 ----
    print("\n[Phase 3] 合并训练数据...")
    tr_combined = tr_v3 + pseudo_labeled
    random.shuffle(tr_combined)
    print(f"  训练集: {len(tr_combined)} 条 (v3:{len(tr_v3)} + pseudo:{len(pseudo_labeled)})")

    for name, data in [("train", tr_combined), ("val", va_v3), ("test", te_v3)]:
        lbl = Counter(r["label"] for r in data)
        print(f"  {name}: {' '.join(f'{LBS[k]}:{v}' for k,v in sorted(lbl.items()))}")

    # ---- Phase 4: 重新训练 ----
    print(f"\n[Phase 4] 重新训练...")
    ds_tr = FDataset(tr_combined, tk, MAX_LEN, vec)
    ds_va = FDataset(va_v3, tk, MAX_LEN, vec)
    ds_te = FDataset(te_v3, tk, MAX_LEN, vec)
    ld_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True)
    ld_va = DataLoader(ds_va, batch_size=BATCH_SIZE)
    ld_te = DataLoader(ds_te, batch_size=BATCH_SIZE)

    model = BertTfidfGatedFusion(tfidf_vocab_size=V, num_classes=8, proj_dim=256)
    model.to(dev)

    opt = torch.optim.AdamW([
        {"params": model.bert.parameters(), "lr": LR_BERT},
        {"params": [p for n, p in model.named_parameters() if "bert" not in n], "lr": LR_OTHER},
    ], weight_decay=WEIGHT_DECAY)

    crit = LabelSmoothingCrossEntropy(eps=LABEL_SMOOTHING)

    best_f1, bad = -1, 0
    art_dir = ROOT / "artifacts" / "bert_fusion_v9"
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

    # ---- Final Test ----
    print(f"\n{'='*60}")
    print(f"  v9 最终测试 (v3原始测试集)")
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

    torch.save(best_state, art_dir / "best_model.pt")
    metrics = {"accuracy": float(acc), "macro_f1": float(f1m),
               "classification_report": rep, "train_size": len(tr_combined),
               "pseudo_labeled": len(pseudo_labeled)}
    (art_dir / "metrics_test.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compare
    v3_path = ROOT / "artifacts" / "bert_fusion" / "metrics_test.json"
    if v3_path.exists():
        v3 = json.loads(v3_path.read_text())
        print(f"\n  v3: acc={v3['accuracy']:.4f}  f1={v3['macro_f1']:.4f}  (1150 train, 模板数据)")
        print(f"  v9: acc={acc:.4f}  f1={f1m:.4f}  ({len(tr_combined)} train, +{len(pseudo_labeled)} pseudo)")
        print(f"  Δ:   acc={acc-v3['accuracy']:+.4f}  f1={f1m-v3['macro_f1']:+.4f}")
        for i, n in enumerate(LBS):
            v3f1 = v3["classification_report"].get(str(i), {}).get("f1-score", 0)
            v9f1 = rep[str(i)]["f1-score"]
            d = v9f1 - v3f1
            icon = "↑" if d > 0.01 else ("↓" if d < -0.01 else "=")
            print(f"    {n:4s}: {v3f1:.3f} → {v9f1:.3f} {icon} {d:+.3f}")

    print("=" * 60)


if __name__ == "__main__":
    main()
