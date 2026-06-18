"""超参数自动调优脚本：使用Optuna进行贝叶斯优化。"""
from __future__ import annotations

import argparse
import os
os.environ["HF_HOME"] = os.path.join(os.path.dirname(__file__), "..", "hf_cache")
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, BertForSequenceClassification
import yaml
from sklearn.metrics import f1_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.io_util import read_jsonl

try:
    import optuna
except ImportError:
    print("Optuna not installed. Install with: pip install optuna")
    sys.exit(1)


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


def train_and_evaluate(params, train_loader, val_loader, device, num_epochs=5):
    model = BertForSequenceClassification.from_pretrained(
        "bert-base-chinese",
        num_labels=5,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    criterion = nn.CrossEntropyLoss(label_smoothing=params["label_smoothing"])

    best_f1 = -1.0
    for epoch in range(num_epochs):
        model.train()
        for input_ids, attention_mask, y in train_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            y = y.to(device)
            
            optimizer.zero_grad()
            logits = model(input_ids, attention_mask).logits
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for input_ids, attention_mask, y in val_loader:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                logits = model(input_ids, attention_mask).logits
                pred = logits.argmax(dim=-1).cpu().numpy().tolist()
                ps.extend(pred)
                ys.extend(y.numpy().tolist())
        
        val_f1 = f1_score(ys, ps, average="macro", zero_division=0)
        if val_f1 > best_f1:
            best_f1 = val_f1
    
    return best_f1


def objective(trial):
    params = {
        "lr": trial.suggest_loguniform("lr", 1e-6, 1e-4),
        "weight_decay": trial.suggest_loguniform("weight_decay", 1e-6, 1e-2),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
        "max_len": trial.suggest_categorical("max_len", [64, 128, 256]),
        "label_smoothing": trial.suggest_uniform("label_smoothing", 0.0, 0.2),
    }

    tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")
    
    train_rows = read_jsonl(ROOT / "data" / "splits" / "train.jsonl")
    val_rows = read_jsonl(ROOT / "data" / "splits" / "val.jsonl")
    
    train_ds = TextDataset(train_rows, tokenizer, params["max_len"])
    val_ds = TextDataset(val_rows, tokenizer, params["max_len"])
    
    train_loader = DataLoader(train_ds, batch_size=params["batch_size"], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=params["batch_size"], shuffle=False, num_workers=0)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    return train_and_evaluate(params, train_loader, val_loader, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    args = ap.parse_args()

    study = optuna.create_study(direction="maximize", study_name="text_classification_tuning")
    study.optimize(objective, n_trials=args.trials)

    print("Best hyperparameters:")
    print(study.best_params)
    print(f"Best validation F1: {study.best_value:.4f}")

    results_path = ROOT / "results" / "optuna_results.yaml"
    with open(results_path, "w", encoding="utf-8") as f:
        yaml.dump({"best_params": study.best_params, "best_value": study.best_value}, f)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()