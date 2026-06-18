"""知识蒸馏训练脚本：使用BERT-large作为教师模型，蒸馏到BERT-base学生模型。"""

# 已废弃：使用英文模型(bert-large-uncased)处理中文数据，不具备实际可用性。
from __future__ import annotations

import argparse
import csv
import os
os.environ["HF_HOME"] = os.path.join(os.path.dirname(__file__), "..", "hf_cache")
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, BertForSequenceClassification
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.io_util import read_jsonl, save_json
from src.metrics_util import compute_metrics, save_metrics
from src.models import BertTfidfGatedFusion
from src.paths import ensure_dir


class TextDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_len: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows[i]
        encoding = self.tokenizer(
            r["text"],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return encoding["input_ids"].flatten(), encoding["attention_mask"].flatten(), torch.tensor(r["label"], dtype=torch.long)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    ys, ps = [], []
    for input_ids, attention_mask, y in loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        logits = model(input_ids, attention_mask)
        pred = logits.argmax(dim=-1).cpu().numpy().tolist()
        ps.extend(pred)
        ys.extend(y.numpy().tolist())
    return np.array(ys, dtype=int), np.array(ps, dtype=int)


def distillation_loss(student_logits, teacher_logits, temperature=2.0, alpha=0.5):
    student_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
    kl_loss = F.kl_div(student_probs, teacher_probs, reduction="batchmean") * (temperature ** 2)
    return kl_loss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    dc = cfg.get("distillation", {})
    max_len = int(dc.get("max_len", 128))
    batch_size = int(dc.get("batch_size", 16))
    epochs = int(dc.get("epochs", 10))
    lr = float(dc.get("lr", 2e-5))
    temperature = float(dc.get("temperature", 2.0))
    alpha = float(dc.get("alpha", 0.5))
    patience = int(dc.get("patience", 3))

    data_dir = ROOT / cfg.get("data_dir", "data")
    art = ensure_dir(ROOT / cfg.get("artifacts_dir", "artifacts") / "distillation")

    train_rows = read_jsonl(data_dir / "splits" / "train.jsonl")
    val_rows = read_jsonl(data_dir / "splits" / "val.jsonl")
    test_rows = read_jsonl(data_dir / "splits" / "test.jsonl")

    student_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    teacher_tokenizer = BertTokenizer.from_pretrained("bert-large-uncased")

    train_ds = TextDataset(train_rows, student_tokenizer, max_len)
    val_ds = TextDataset(val_rows, student_tokenizer, max_len)
    test_ds = TextDataset(test_rows, student_tokenizer, max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    teacher_model = BertForSequenceClassification.from_pretrained(
        "bert-large-uncased",
        num_labels=5,
        output_hidden_states=False,
    ).to(device)
    teacher_model.eval()

    student_model = BertForSequenceClassification.from_pretrained(
        "bert-base-uncased",
        num_labels=5,
        output_hidden_states=False,
    ).to(device)

    opt = torch.optim.AdamW(student_model.parameters(), lr=lr)
    ce_criterion = nn.CrossEntropyLoss()

    log_path = art / "train_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_macro_f1"])

    from sklearn.metrics import f1_score

    best_f1 = -1.0
    bad = 0
    best_state = None

    for ep in range(1, epochs + 1):
        student_model.train()
        losses = []
        for input_ids, attention_mask, y in tqdm(train_loader, desc=f"distillation ep{ep}"):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            y = y.to(device)

            opt.zero_grad()

            student_logits = student_model(input_ids, attention_mask).logits

            with torch.no_grad():
                teacher_input_ids = teacher_tokenizer(
                    [train_rows[i]["text"] for i in range(len(input_ids))],
                    truncation=True,
                    max_length=max_len,
                    padding="max_length",
                    return_tensors="pt",
                )["input_ids"].to(device)
                teacher_logits = teacher_model(teacher_input_ids).logits

            ce_loss = ce_criterion(student_logits, y)
            kl_loss = distillation_loss(student_logits, teacher_logits, temperature)
            loss = (1 - alpha) * ce_loss + alpha * kl_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(student_model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())

        tr_loss = float(np.mean(losses)) if losses else 0.0
        yt, yp = evaluate(student_model, val_loader, device)
        vf1 = f1_score(yt, yp, average="macro", zero_division=0)
        with log_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, tr_loss, vf1])
        print(f"epoch {ep} train_loss={tr_loss:.4f} val_macro_f1={vf1:.4f}")

        if vf1 > best_f1:
            best_f1 = vf1
            bad = 0
            best_state = {k: v.cpu().clone() for k, v in student_model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print("early stopping")
                break

    if best_state is None:
        best_state = {k: v.cpu() for k, v in student_model.state_dict().items()}
    student_model.load_state_dict(best_state)

    torch.save(
        {"model_state_dict": best_state, "max_len": max_len},
        art / "distillation_best.pt",
    )

    yt, yp = evaluate(student_model, test_loader, device)
    save_metrics(art / "metrics_test.json", compute_metrics(yt, yp, num_classes=5))
    print("test ->", art / "metrics_test.json")


if __name__ == "__main__":
    main()