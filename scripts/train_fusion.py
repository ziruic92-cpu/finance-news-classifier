"""
特征层融合：TF-IDF 稠密投影 + 1D-DenseNet 池化特征 concat，联合反向传播（多 param_groups 学习率）。
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.utils.data import DataLoader, Dataset
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.io_util import read_jsonl, save_json
from src.metrics_util import compute_metrics, save_metrics
from src.models import FusionModel
from src.paths import ensure_dir
from src.text_vocab import build_vocab, encode_text, save_vocab


class FusionDataset(Dataset):
    def __init__(self, rows: list[dict], stoi: dict[str, int], max_len: int, vec: TfidfVectorizer):
        self.rows = rows
        self.stoi = stoi
        self.max_len = max_len
        self.vec = vec

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows[i]
        tid = encode_text(r["text"], self.stoi, self.max_len)
        # 单行 tfidf -> dense
        x = self.vec.transform([r["text"]]).toarray().astype(np.float32).ravel()
        return torch.from_numpy(x), torch.tensor(tid, dtype=torch.long), torch.tensor(r["label"], dtype=torch.long)


@torch.no_grad()
def evaluate_fusion(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    ys, ps = [], []
    for tf, seq, y in loader:
        tf = tf.to(device)
        seq = seq.to(device)
        logits = model(tf, seq)
        pred = logits.argmax(dim=-1).cpu().numpy().tolist()
        ps.extend(pred)
        ys.extend(y.numpy().tolist())
    return np.array(ys, dtype=int), np.array(ps, dtype=int)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    fc = cfg.get("fusion", {})
    tfidf_max = int(fc.get("tfidf_max_features", 10000))
    ng = tuple(fc.get("tfidf_ngram_range", [1, 2]))
    min_df = int(fc.get("tfidf_min_df", 2))
    proj_dim = int(fc.get("proj_dim", 128))
    max_len = int(fc.get("max_len", 256))
    vocab_max = int(fc.get("vocab_max_size", 20000))
    embed_dim = int(fc.get("densenet_embed_dim", 128))
    growth_rate = int(fc.get("densenet_growth_rate", 32))
    block_layers = tuple(fc.get("densenet_block_layers", [3, 3, 3]))
    batch_size = int(fc.get("batch_size", 24))
    epochs = int(fc.get("epochs", 35))
    lr_d = float(fc.get("lr_densenet", 5e-4))
    lr_t = float(fc.get("lr_tfidf_proj", 1e-3))
    lr_f = float(fc.get("lr_fusion", 1e-3))
    wd = float(fc.get("weight_decay", 1e-4))
    patience = int(fc.get("patience", 6))

    data_dir = ROOT / cfg.get("data_dir", "data")
    prep = ensure_dir(ROOT / cfg.get("artifacts_dir", "artifacts") / "preprocess")
    art = ensure_dir(ROOT / cfg.get("artifacts_dir", "artifacts") / "fusion")

    train_rows = read_jsonl(data_dir / "splits" / "train.jsonl")
    val_rows = read_jsonl(data_dir / "splits" / "val.jsonl")
    test_rows = read_jsonl(data_dir / "splits" / "test.jsonl")

    tr_texts = [r["text"] for r in train_rows]
    vec = TfidfVectorizer(max_features=tfidf_max, ngram_range=ng, min_df=min_df)
    vec.fit(tr_texts)
    joblib.dump(vec, prep / "tfidf_vectorizer_fusion.joblib")
    V = len(vec.get_feature_names_out())

    stoi = build_vocab(tr_texts, vocab_max)
    save_vocab(prep / "vocab_fusion.json", stoi)
    vs = len(stoi)

    train_ds = FusionDataset(train_rows, stoi, max_len, vec)
    val_ds = FusionDataset(val_rows, stoi, max_len, vec)
    test_ds = FusionDataset(test_rows, stoi, max_len, vec)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    densenet_kwargs = {
        "embed_dim": embed_dim,
        "growth_rate": growth_rate,
        "block_layers": block_layers,
        "dropout": 0.25,
    }
    model = FusionModel(
        tfidf_vocab_size=V,
        seq_vocab_size=vs,
        num_classes=5,
        proj_dim=proj_dim,
        densenet_kwargs=densenet_kwargs,
    ).to(device)

    opt = torch.optim.AdamW(
        [
            {"params": model.densenet.parameters(), "lr": lr_d},
            {"params": model.tfidf_proj.parameters(), "lr": lr_t},
            {"params": list(model.ln.parameters()) + list(model.head.parameters()), "lr": lr_f},
        ],
        weight_decay=wd,
    )
    crit = nn.CrossEntropyLoss()

    log_path = art / "train_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_macro_f1"])

    from sklearn.metrics import f1_score

    best_f1 = -1.0
    bad = 0
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for tf, seq, y in tqdm(train_loader, desc=f"fusion ep{ep}"):
            tf = tf.to(device)
            seq = seq.to(device)
            y = y.to(device)
            opt.zero_grad()
            logits = model(tf, seq)
            loss = crit(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        tr_loss = float(np.mean(losses)) if losses else 0.0
        yt, yp = evaluate_fusion(model, val_loader, device)
        vf1 = f1_score(yt, yp, average="macro", zero_division=0)
        with log_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, tr_loss, vf1])
        print(f"epoch {ep} train_loss={tr_loss:.4f} val_macro_f1={vf1:.4f}")
        if vf1 > best_f1:
            best_f1 = vf1
            bad = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print("early stopping")
                break

    if best_state is None:
        best_state = {k: v.cpu() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    torch.save(
        {
            "model_state_dict": best_state,
            "tfidf_vocab_size": V,
            "seq_vocab_size": vs,
            "proj_dim": proj_dim,
            "max_len": max_len,
            "densenet_kwargs": densenet_kwargs,
        },
        art / "fusion_best.pt",
    )
    save_json(
        art / "config.json",
        {
            "seed": seed,
            "tfidf_max_features": tfidf_max,
            "max_len": max_len,
            "block_layers": list(block_layers),
        },
    )

    model.to(device)
    yt, yp = evaluate_fusion(model, test_loader, device)
    save_metrics(art / "metrics_test.json", compute_metrics(yt, yp, num_classes=5))
    print("test ->", art / "metrics_test.json")


if __name__ == "__main__":
    main()
