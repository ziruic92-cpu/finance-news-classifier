"""1D-DenseNet 文本分类：词表仅 train；早停保存 best.pt。"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.io_util import read_jsonl, save_json
from src.metrics_util import compute_metrics, save_metrics
from src.models import DenseNet1DText
from src.paths import ensure_dir
from src.text_vocab import build_vocab, encode_text, save_vocab


class JsonlTextDataset(Dataset):
    def __init__(self, rows: list[dict], stoi: dict[str, int], max_len: int):
        self.rows = rows
        self.stoi = stoi
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        r = self.rows[i]
        ids = encode_text(r["text"], self.stoi, self.max_len)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(r["label"], dtype=torch.long)


def macro_f1_np(y_true: np.ndarray, y_pred: np.ndarray, ncls: int = 5) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    ys: list[int] = []
    ps: list[int] = []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        pred = logits.argmax(dim=-1).cpu().numpy().tolist()
        ps.extend(pred)
        ys.extend(y.numpy().tolist())
    y_true = np.array(ys, dtype=int)
    y_pred = np.array(ps, dtype=int)
    return macro_f1_np(y_true, y_pred), y_true, y_pred


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    dc = cfg.get("densenet1d", {})
    max_len = int(dc.get("max_len", 256))
    vocab_max = int(dc.get("vocab_max_size", 20000))
    embed_dim = int(dc.get("embed_dim", 128))
    growth_rate = int(dc.get("growth_rate", 32))
    block_layers = tuple(dc.get("block_layers", [4, 4, 4]))
    num_classes = int(dc.get("num_classes", 5))
    batch_size = int(dc.get("batch_size", 32))
    epochs = int(dc.get("epochs", 40))
    lr = float(dc.get("lr", 1e-3))
    wd = float(dc.get("weight_decay", 1e-4))
    patience = int(dc.get("patience", 6))

    data_dir = ROOT / cfg.get("data_dir", "data")
    art = ensure_dir(ROOT / cfg.get("artifacts_dir", "artifacts") / "baseline_densenet1d")
    prep = ensure_dir(ROOT / cfg.get("artifacts_dir", "artifacts") / "preprocess")

    train_rows = read_jsonl(data_dir / "splits" / "train.jsonl")
    val_rows = read_jsonl(data_dir / "splits" / "val.jsonl")
    test_rows = read_jsonl(data_dir / "splits" / "test.jsonl")

    stoi = build_vocab([r["text"] for r in train_rows], vocab_max)
    save_vocab(prep / "vocab_densenet.json", stoi)
    vs = len(stoi)

    train_ds = JsonlTextDataset(train_rows, stoi, max_len)
    val_ds = JsonlTextDataset(val_rows, stoi, max_len)
    test_ds = JsonlTextDataset(test_rows, stoi, max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DenseNet1DText(
        vocab_size=vs,
        num_classes=num_classes,
        embed_dim=embed_dim,
        growth_rate=growth_rate,
        block_layers=block_layers,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    crit = nn.CrossEntropyLoss()

    log_path = art / "train_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_macro_f1"])

    best_f1 = -1.0
    bad = 0
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y in tqdm(train_loader, desc=f"epoch {ep}"):
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        tr_loss = float(np.mean(losses)) if losses else 0.0
        val_f1, _, _ = evaluate(model, val_loader, device)
        with log_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, tr_loss, val_f1])
        print(f"epoch {ep} train_loss={tr_loss:.4f} val_macro_f1={val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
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
            "vocab_path": str(prep / "vocab_densenet.json"),
            "max_len": max_len,
            "model_cfg": {
                "vocab_size": vs,
                "num_classes": num_classes,
                "embed_dim": embed_dim,
                "growth_rate": growth_rate,
                "block_layers": list(block_layers),
            },
        },
        art / "best.pt",
    )
    save_json(
        art / "config.json",
        {
            "seed": seed,
            "max_len": max_len,
            "vocab_size": vs,
            "block_layers": list(block_layers),
        },
    )

    model.to(device)
    _, y_true, y_pred = evaluate(model, test_loader, device)
    save_metrics(art / "metrics_test.json", compute_metrics(y_true, y_pred, num_classes=num_classes))
    print("test saved ->", art / "metrics_test.json")


if __name__ == "__main__":
    main()
