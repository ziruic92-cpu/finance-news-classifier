from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterator[dict[str, Any]] | list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


class FDataset(Dataset):
    """训练用 Dataset: BERT tokenizer + TF-IDF 向量"""
    def __init__(self, rows, tk, ml, vec):
        self.r = rows
        self.tk = tk
        self.ml = ml
        self.vec = vec

    def __len__(self):
        return len(self.r)

    def __getitem__(self, i):
        r = self.r[i]
        enc = self.tk(r["text"], truncation=True, max_length=self.ml,
                       padding="max_length", return_tensors="pt")
        tf = self.vec.transform([r["text"]]).toarray().astype(np.float32).ravel()
        return (enc["input_ids"].flatten(), enc["attention_mask"].flatten(),
                torch.from_numpy(tf), torch.tensor(r["label"], dtype=torch.long))


def load(f):
    """读取 JSONL 文件，返回 dict 列表"""
    return [json.loads(l) for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()]
