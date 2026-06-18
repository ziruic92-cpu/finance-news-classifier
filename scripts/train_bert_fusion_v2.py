"""
门控融合 v2 增强训练脚本
  - Focal Loss: 解决类别不平衡 (γ=2.0)
  - 标签平滑: 防止过拟合 (ε=0.1)
  - 余弦退火LR调度: 稳定收敛
  - 消融实验支持: --ablation flag 控制变量
  - 增强TF-IDF: ngram(1,3), max_feat=5000, sublinear_tf
"""

from __future__ import annotations

import os, sys, argparse, csv, json, time
from pathlib import Path
import numpy as np
import joblib
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from transformers import BertTokenizer
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class FocalLoss(nn.Module):
    """Focal Loss: FL = -α(1-p_t)^γ * log(p_t)"""
    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor | None = None, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        if self.alpha is not None:
            if self.alpha.device != logits.device:
                self.alpha = self.alpha.to(logits.device)
            focal_loss = self.alpha[targets] * focal_loss
        if self.reduction == "mean":
            return focal_loss.mean()
        return focal_loss.sum()


class LabelSmoothingCrossEntropy(nn.Module):
    """Label Smoothing + CrossEntropy"""
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        nll_loss = -log_probs.gather(dim=-1, index=targets.unsqueeze(1)).squeeze(1)
        smooth_loss = -log_probs.mean(dim=-1)
        return ((1 - self.smoothing) * nll_loss + self.smoothing * smooth_loss).mean()


class BertFusionDataset(Dataset):
    def __init__(self, rows, tokenizer, max_len, vec):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.vec = vec

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        encoding = self.tokenizer(
            r["text"], truncation=True, max_length=self.max_len,
            padding="max_length", return_tensors="pt",
        )
        tfidf = self.vec.transform([r["text"]]).toarray().astype(np.float32).ravel()
        return (
            encoding["input_ids"].flatten(),
            encoding["attention_mask"].flatten(),
            torch.from_numpy(tfidf),
            torch.tensor(r["label"], dtype=torch.long),
        )


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    for input_ids, mask, tfidf, y in loader:
        logits = model(input_ids.to(device), mask.to(device), tfidf.to(device))
        pred = logits.argmax(dim=-1).cpu().numpy().tolist()
        ps.extend(pred)
        ys.extend(y.numpy().tolist())
    return np.array(ys, dtype=int), np.array(ps, dtype=int)


def read_jsonl(path):
    if not Path(path).exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compute_class_weights(y: list[int], num_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes)
    counts = np.maximum(counts, 1)
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float)


def get_cosine_schedule(optimizer, epochs, warmup_ratio=0.1):
    from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
    return CosineAnnealingWarmRestarts(optimizer, T_0=epochs, T_mult=1, eta_min=1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--model", type=str, default="improved",
                    choices=["baseline", "improved", "simple"],
                    help="模型变体: baseline=旧模型, improved=多头门控, simple=旧门控+深分类头")
    ap.add_argument("--loss", type=str, default="focal",
                    choices=["ce", "focal", "ls"],
                    help="损失函数: ce, focal, ls(label_smoothing)")
    ap.add_argument("--lr_schedule", default="cosine",
                    choices=["none", "cosine"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--output_tag", type=str, default="",
                    help="输出目录后缀, 用于消融实验区分")
    args = ap.parse_args()

    # ─── Config ───
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    bf = cfg.get("bert_fusion", {})
    max_len = int(bf.get("max_len", 128))
    proj_dim = int(bf.get("proj_dim", 256))
    batch_size = int(bf.get("batch_size", 16))
    lr_bert = float(bf.get("lr_bert", 2e-5))
    lr_other = float(bf.get("lr_other", 1e-3))
    wd = float(bf.get("weight_decay", 1e-4))
    patience = int(bf.get("patience", 5))
    bert_model = bf.get("bert_model", "bert-base-chinese")

    # 增强TF-IDF参数
    tfidf_max = 3000
    ngram_range = (1, 2)
    min_df = 1

    os.environ["HF_HOME"] = str(ROOT / "hf_cache")
    os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

    data_dir = ROOT / cfg.get("data_dir", "data")
    art_tag = args.output_tag or f"v2_{args.model}_{args.loss}"
    art_dir = ROOT / cfg.get("artifacts_dir", "artifacts") / f"bert_fusion_{art_tag}"
    prep_dir = ROOT / cfg.get("artifacts_dir", "artifacts") / "preprocess"
    art_dir.mkdir(parents=True, exist_ok=True)
    prep_dir.mkdir(parents=True, exist_ok=True)

    # ─── Data ───
    train_rows = read_jsonl(data_dir / "splits" / "train.jsonl")
    val_rows = read_jsonl(data_dir / "splits" / "val.jsonl")
    test_rows = read_jsonl(data_dir / "splits" / "test.jsonl")

    tr_texts = [r["text"] for r in train_rows]
    vec = TfidfVectorizer(
        max_features=tfidf_max, ngram_range=ngram_range,
        min_df=min_df, sublinear_tf=True
    )
    vec.fit(tr_texts)
    V = len(vec.get_feature_names_out())
    print(f"TF-IDF词表: {V} 特征 (ngram={ngram_range})")

    tokenizer = BertTokenizer.from_pretrained(bert_model)

    train_ds = BertFusionDataset(train_rows, tokenizer, max_len, vec)
    val_ds = BertFusionDataset(val_rows, tokenizer, max_len, vec)
    test_ds = BertFusionDataset(test_rows, tokenizer, max_len, vec)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # ─── Model ───
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 8

    if args.model == "improved":
        from src.models.bert_fusion_v2 import BertTfidfMultiHeadGatedFusion
        model = BertTfidfMultiHeadGatedFusion(
            tfidf_vocab_size=V, num_classes=num_classes, proj_dim=proj_dim,
            bert_model_name=bert_model, num_heads=4,
            use_layer_aggregation=True, residual_fusion=True,
        )
    elif args.model == "simple":
        from src.models.bert_fusion_v2 import BertTfidfSimpleGatedFusion
        model = BertTfidfSimpleGatedFusion(
            tfidf_vocab_size=V, num_classes=num_classes, proj_dim=proj_dim,
            bert_model_name=bert_model,
        )
    else:
        from src.models.bert_fusion import BertTfidfGatedFusion
        model = BertTfidfGatedFusion(
            tfidf_vocab_size=V, num_classes=num_classes, proj_dim=proj_dim,
            bert_model_name=bert_model,
        )
    model.to(device)
    print(f"模型: {type(model).__name__}, 参数: {sum(p.numel() for p in model.parameters()):,}")

    # ─── Optimizer ───
    opt = torch.optim.AdamW(
        [
            {"params": model.bert.parameters(), "lr": lr_bert},
            {"params": [p for n, p in model.named_parameters() if "bert" not in n], "lr": lr_other},
        ],
        weight_decay=wd,
    )

    # LR Scheduler
    scheduler = None
    if args.lr_schedule == "cosine":
        scheduler = get_cosine_schedule(opt, args.epochs)

    # ─── Loss ───
    if args.loss == "focal":
        train_labels = [r["label"] for r in train_rows]
        alpha = compute_class_weights(train_labels, num_classes)
        crit = FocalLoss(gamma=2.0, alpha=alpha)
        print(f"Focal Loss (γ=2.0), 类别权重: {alpha.numpy().round(3)}")
    elif args.loss == "ls":
        crit = LabelSmoothingCrossEntropy(smoothing=0.1)
        print("Label Smoothing (ε=0.1)")
    else:
        crit = nn.CrossEntropyLoss()
        print("CrossEntropy Loss")

    # ─── Training ───
    log_path = art_dir / "train_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_macro_f1", "val_acc", "lr"])

    best_f1 = -1.0
    bad = 0
    best_state = None

    start_time = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for input_ids, mask, tfidf, y in tqdm(train_loader, desc=f"ep{ep}"):
            input_ids, mask, tfidf, y = input_ids.to(device), mask.to(device), tfidf.to(device), y.to(device)
            opt.zero_grad()
            logits = model(input_ids, mask, tfidf)
            loss = crit(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())

        tr_loss = float(np.mean(losses)) if losses else 0.0
        yt, yp = evaluate(model, val_loader, device)
        vf1 = f1_score(yt, yp, average="macro", zero_division=0)
        vacc = (yt == yp).mean()
        lr_now = opt.param_groups[0]["lr"]

        with log_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, tr_loss, vf1, vacc, lr_now])
        print(f"ep{ep} loss={tr_loss:.4f} val_f1={vf1:.4f} val_acc={vacc:.4f} lr={lr_now:.2e}")

        if vf1 > best_f1:
            best_f1 = vf1
            bad = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_ep = ep
        else:
            bad += 1
            if bad >= patience:
                print(f"early stopping at epoch {ep}")
                break

        if scheduler:
            scheduler.step()

    elapsed = time.time() - start_time
    print(f"训练完成: {elapsed/60:.1f}min, best_ep={best_ep}, best_val_f1={best_f1:.4f}")

    if best_state is None:
        best_state = {k: v.cpu() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.to(device)

    # ─── Save ───
    torch.save(
        {"model_state_dict": best_state, "tfidf_vocab_size": V,
         "proj_dim": proj_dim, "max_len": max_len, "bert_model": bert_model},
        art_dir / "bert_fusion_best.pt",
    )
    joblib.dump(vec, prep_dir / f"tfidf_vectorizer_{art_tag}.joblib")

    with open(art_dir / "config.json", "w") as f:
        json.dump({
            "model": type(model).__name__, "loss": args.loss,
            "tfidf_max_features": tfidf_max, "ngram_range": list(ngram_range),
            "epochs": args.epochs, "best_epoch": best_ep, "best_val_f1": best_f1,
        }, f, indent=2)

    # ─── Test ───
    yt, yp = evaluate(model, test_loader, device)
    report = classification_report(yt, yp, digits=4, zero_division=0, output_dict=True)
    cm = confusion_matrix(yt, yp).tolist()
    test_acc = (yt == yp).mean()
    test_f1 = f1_score(yt, yp, average="macro", zero_division=0)

    result = {
        "accuracy": test_acc,
        "macro_f1": test_f1,
        "confusion_matrix": cm,
        "classification_report": report,
        "val_best_f1": best_f1,
        "training_minutes": round(elapsed / 60, 1),
    }
    with open(art_dir / "metrics_test.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{'='*60}")
    print(f"测试结果 ({art_tag}):")
    print(f"  accuracy={test_acc:.4f}  macro_f1={test_f1:.4f}")
    print(f"  各类F1:")
    label_names = ["货币", "股市", "外汇", "公司", "国际", "金科", "理财", "其他"]
    for i, name in enumerate(label_names):
        key = str(i)
        f1_val = report.get(key, {}).get("f1-score", 0)
        print(f"    {name}: {f1_val:.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
