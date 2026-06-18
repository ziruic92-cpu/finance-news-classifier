"""
BERT + TF-IDF+LR 校准集成训练脚本 (v4)

变更 (vs v3.1):
  - TF-IDF 分支: 预训练 TF-IDF+LR (20K 特征, C=4.0, saga)，冻结
  - BERT 分支: 只学 TF-IDF+LR 捕获不到的残差
  - 可学习温度: 控制 BERT 贡献比例，初始 ~20%
  - 输入简化: Dataset 传原始文本给 TF-IDF+LR，不传 tfidf dense
"""
from __future__ import annotations

import os
os.environ["HF_HOME"] = os.path.join(os.path.dirname(__file__), "..", "hf_cache")
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.io_util import read_jsonl, save_json
from src.metrics_util import compute_metrics, save_metrics
from src.models import BertTfidfLRCalibratedEnsemble
from src.paths import ensure_dir
from src.torch_util import EMA


# ── 中文数据增强 ──

def chinese_random_delete(text: str, p: float = 0.05) -> str:
    chars = list(text)
    if len(chars) <= 3:
        return text
    n_del = max(1, int(len(chars) * p))
    indices = random.sample(range(len(chars)), n_del)
    return "".join(c for i, c in enumerate(chars) if i not in indices)


def chinese_swap_adjacent(text: str, p: float = 0.08) -> str:
    chars = list(text)
    for i in range(len(chars) - 1):
        if random.random() < p:
            c1, c2 = chars[i], chars[i + 1]
            if '一' <= c1 <= '鿿' and '一' <= c2 <= '鿿':
                chars[i], chars[i + 1] = chars[i + 1], chars[i]
    return "".join(chars)


def augment_chinese(text: str, aug_prob: float = 0.5) -> str:
    if random.random() > aug_prob:
        return text
    aug_fn = random.choice([chinese_random_delete, chinese_swap_adjacent])
    return aug_fn(text)


# ── Dataset ──

class BertFusionDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        tokenizer,
        max_len: int,
        augment: bool = False,
    ):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows[i]
        text = r["text"]
        if self.augment:
            text = augment_chinese(text, aug_prob=0.5)
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return (
            encoding["input_ids"].flatten(),
            encoding["attention_mask"].flatten(),
            text,  # 原始文本 → TF-IDF+LR 使用
            torch.tensor(r["label"], dtype=torch.long),
        )


# ── 评估 ──

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    ps_bert, ps_lr = [], []

    for input_ids, attention_mask, texts, y in loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        output = model(input_ids, attention_mask, list(texts))

        pred = output["logits"].argmax(dim=-1).cpu().numpy().tolist()
        ps.extend(pred)
        ys.extend(y.numpy().tolist())

        pb = output["logits_bert"].argmax(dim=-1).cpu().numpy().tolist()
        ps_bert.extend(pb)

        pl = output["logits_lr"].argmax(dim=-1).cpu().numpy().tolist()
        ps_lr.extend(pl)

    y_true = np.array(ys, dtype=int)
    result = {"y_true": y_true, "y_pred": np.array(ps, dtype=int)}
    result["bert_only_acc"] = float(np.mean(np.array(ps_bert) == y_true))
    result["lr_only_acc"] = float(np.mean(np.array(ps_lr) == y_true))
    if hasattr(model, "logit_temperature"):
        result["bert_weight"] = float(torch.sigmoid(model.logit_temperature).item())
    return result


# ── 主函数 ──

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    bf = cfg.get("bert_fusion", {})
    tl = cfg.get("tfidf_lr", {})

    max_len = int(bf.get("max_len", 64))
    dropout = float(bf.get("dropout", 0.3))
    freeze_bert_layers = int(bf.get("freeze_bert_layers", 10))
    use_layer_agg = bool(bf.get("use_layer_aggregation", True))

    batch_size = int(bf.get("batch_size", 32))
    epochs = int(bf.get("epochs", 25))
    lr_bert = float(bf.get("lr_bert", 5e-5))
    lr_other = float(bf.get("lr_other", 2e-3))
    wd = float(bf.get("weight_decay", 1e-4))
    patience = int(bf.get("patience", 8))
    bert_model = str(bf.get("bert_model", "bert-base-chinese"))
    ema_decay = float(bf.get("ema_decay", 0.999))
    use_class_weights = bool(bf.get("use_class_weights", True))

    # TF-IDF+LR config
    lr_max_features = int(tl.get("max_features", 20000))
    lr_ng = tuple(tl.get("ngram_range", [1, 2]))
    lr_min_df = int(tl.get("min_df", 2))
    lr_C = float(tl.get("C", 4.0))
    lr_max_iter = int(tl.get("max_iter", 2000))
    lr_solver = str(tl.get("solver", "saga"))

    os.environ["HF_HOME"] = str(ROOT / "hf_cache")
    os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

    data_dir = ROOT / cfg.get("data_dir", "data")
    art = ensure_dir(ROOT / cfg.get("artifacts_dir", "artifacts") / "bert_fusion")
    lr_art = ensure_dir(ROOT / cfg.get("artifacts_dir", "artifacts") / "baseline_tfidf_lr")

    print("=" * 60)
    print("  BERT + TF-IDF+LR Calibrated Ensemble (v4)")
    print("=" * 60)

    # ── 加载数据 + 去重 ──
    train_rows = read_jsonl(data_dir / "splits" / "train.jsonl")
    val_rows = read_jsonl(data_dir / "splits" / "val.jsonl")
    test_rows = read_jsonl(data_dir / "splits" / "test.jsonl")

    seen = set()
    deduped = []
    for r in train_rows:
        if r["text"] not in seen:
            seen.add(r["text"])
            deduped.append(r)
    n_dup = len(train_rows) - len(deduped)
    if n_dup > 0:
        print(f"  [DEDUP] {n_dup} duplicates removed -> {len(deduped)} train")
    train_rows = deduped

    print(f"  Train: {len(train_rows)}  Val: {len(val_rows)}  Test: {len(test_rows)}")

    # ── Step 1: 训练 TF-IDF+LR ──
    print(f"\n  [Step 1] Training TF-IDF+LR baseline...")
    X_tr = [r["text"] for r in train_rows]
    y_tr = np.array([r["label"] for r in train_rows])
    X_va = [r["text"] for r in val_rows]
    y_va = np.array([r["label"] for r in val_rows])
    X_te = [r["text"] for r in test_rows]
    y_te = np.array([r["label"] for r in test_rows])

    # Char ngram 对中文短文本最有效（word-level 在中文上每字单独成词，效果极差）
    vec = TfidfVectorizer(
        max_features=lr_max_features, ngram_range=lr_ng, min_df=lr_min_df,
        analyzer='char',
    )
    X_tr_t = vec.fit_transform(X_tr)
    X_va_t = vec.transform(X_va)

    # Train on train set, validate on val
    clf = LogisticRegression(
        C=lr_C, max_iter=lr_max_iter, solver=lr_solver, n_jobs=-1, random_state=seed
    )
    clf.fit(X_tr_t, y_tr)
    pred_va = clf.predict(X_va_t)
    lr_val_acc = float(np.mean(pred_va == y_va))
    pred_te = clf.predict(vec.transform(X_te))
    lr_test_acc = float(np.mean(pred_te == y_te))
    from sklearn.metrics import f1_score
    lr_val_f1 = float(f1_score(y_va, pred_va, average="macro", zero_division=0))
    lr_test_f1 = float(f1_score(y_te, pred_te, average="macro", zero_division=0))

    print(f"  TF-IDF+LR: val_acc={lr_val_acc:.4f} val_f1={lr_val_f1:.4f}")
    print(f"  TF-IDF+LR: test_acc={lr_test_acc:.4f} test_f1={lr_test_f1:.4f}")

    # Save TF-IDF+LR
    joblib.dump(vec, lr_art / "tfidf_vectorizer.joblib")
    joblib.dump(clf, lr_art / "logistic_regression.joblib")
    joblib.dump(vec, art / "tfidf_vectorizer_lr.joblib")
    joblib.dump(clf, art / "logistic_regression.joblib")

    # ── 类别权重 ──
    label_counts = Counter(r["label"] for r in train_rows)
    class_weights = None
    if use_class_weights:
        raw_w = [1.0 / np.sqrt(max(label_counts.get(i, 1), 1)) for i in range(8)]
        raw_w = np.array(raw_w) / np.sum(raw_w) * 8
        class_weights = torch.tensor(raw_w, dtype=torch.float32)

    # ── Step 2: BERT + TF-IDF+LR 集成 ──
    print(f"\n  [Step 2] Training BERT + TF-IDF+LR ensemble...")
    tokenizer = BertTokenizer.from_pretrained(bert_model)

    num_workers = 0
    train_ds = BertFusionDataset(train_rows, tokenizer, max_len, augment=True)
    val_ds = BertFusionDataset(val_rows, tokenizer, max_len, augment=False)
    test_ds = BertFusionDataset(test_rows, tokenizer, max_len, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    model = BertTfidfLRCalibratedEnsemble(
        num_classes=8,
        bert_model_name=bert_model,
        dropout=dropout,
        freeze_bert_layers=freeze_bert_layers,
        use_layer_aggregation=use_layer_agg,
    ).to(device)

    # 注入预训练的 TF-IDF+LR
    model.set_tfidf_lr(vec, clf)

    total_p = sum(p.numel() for p in model.parameters())
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params: {total_p:,} (trainable {trainable_p:,} = {trainable_p/total_p*100:.1f}%)")
    init_bw = torch.sigmoid(model.logit_temperature).item()
    print(f"  Initial BERT weight: {init_bw:.4f} (TF-IDF+LR weight: {1-init_bw:.4f})")

    # Optimizer: BERT unfrozen + BERT head
    bert_params = []
    other_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "bert" in name:
            bert_params.append(param)
        else:
            other_params.append(param)

    opt = torch.optim.AdamW(
        [
            {"params": bert_params, "lr": lr_bert},
            {"params": other_params, "lr": lr_other},
        ],
        weight_decay=wd,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    crit = nn.CrossEntropyLoss(
        weight=class_weights.to(device) if class_weights is not None else None
    )

    ema = EMA(model, decay=ema_decay)

    log_path = art / "train_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            "epoch", "train_loss", "val_macro_f1",
            "bert_only_acc", "lr_only_acc", "bert_weight",
        ])

    best_f1 = -1.0
    bad = 0
    best_state = None

    print(f"\n  {'='*50}")
    print(f"  Training ({epochs} epochs, patience={patience})")
    print(f"  {'='*50}")

    for ep in range(1, epochs + 1):
        model.train()
        losses = []

        if ep <= 3:
            warmup_scale = ep / 3.0
            opt.param_groups[0]["lr"] = lr_bert * warmup_scale
            opt.param_groups[1]["lr"] = lr_other * warmup_scale

        pbar = tqdm(train_loader, desc=f"Epoch {ep:02d}/{epochs}")
        for input_ids, attention_mask, texts, y in pbar:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            y = y.to(device)

            opt.zero_grad()
            output = model(input_ids, attention_mask, list(texts))
            loss = crit(output["logits"], y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update()
            losses.append(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        tr_loss = float(np.mean(losses)) if losses else 0.0

        ema.apply_shadow()
        eval_result = evaluate(model, val_loader, device)
        ema.restore()

        yt = eval_result["y_true"]
        yp = eval_result["y_pred"]
        vf1 = f1_score(yt, yp, average="macro", zero_division=0)
        b_acc = eval_result.get("bert_only_acc", 0)
        l_acc = eval_result.get("lr_only_acc", 0)
        bw = eval_result.get("bert_weight", 0)

        with log_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, tr_loss, vf1, b_acc, l_acc, bw])

        print(f"  Epoch {ep:02d} | loss={tr_loss:.4f} f1={vf1:.4f} "
              f"| BERT={b_acc:.3f} LR={l_acc:.3f} w_bert={bw:.3f}")

        if vf1 > best_f1:
            best_f1 = vf1
            bad = 0
            ema.apply_shadow()
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            ema.restore()
            print(f"  [BEST] New best F1: {vf1:.4f}")
        else:
            bad += 1
            if bad >= patience:
                print(f"  [STOP] Early stopping at epoch {ep}")
                break

        scheduler.step()

    # ── 测试 ──
    if best_state is None:
        best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)

    torch.save(
        {
            "model_state_dict": best_state,
            "num_classes": 8,
            "max_len": max_len,
            "bert_model": bert_model,
            "freeze_bert_layers": freeze_bert_layers,
            "bert_weight": float(torch.sigmoid(model.logit_temperature).item()),
        },
        art / "bert_fusion_best.pt",
    )

    model.to(device)
    model.eval()
    test_result = evaluate(model, test_loader, device)
    yt = test_result["y_true"]
    yp = test_result["y_pred"]
    metrics_test = compute_metrics(yt, yp, num_classes=8)
    save_metrics(art / "metrics_test.json", metrics_test)

    print(f"\n{'='*60}")
    print(f"  Final Results")
    print(f"{'='*60}")
    print(f"  TF-IDF+LR baseline:       acc={lr_test_acc:.4f}  f1={lr_test_f1:.4f}")
    print(f"  BERT only:                acc={test_result.get('bert_only_acc', 0):.4f}")
    print(f"  Ensemble (BERT+LR):       acc={metrics_test['accuracy']:.4f}  f1={metrics_test['macro_f1']:.4f}")
    print(f"  Learned BERT weight:      {test_result.get('bert_weight', 0):.4f}")

    improvement = (metrics_test['accuracy'] - lr_test_acc) * 100
    print(f"  Improvement over LR:      {improvement:+.2f}%")
    print(f"  Model saved to: {art / 'bert_fusion_best.pt'}")


if __name__ == "__main__":
    main()
