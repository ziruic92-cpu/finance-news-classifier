from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from .io_util import save_json


_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def build_vocab(train_texts: list[str], max_size: int) -> dict[str, int]:
    c = Counter()
    for t in train_texts:
        c.update(tokenize(t))
    most = [w for w, _ in c.most_common(max_size - 2)]
    stoi = {"<pad>": 0, "<unk>": 1}
    for w in most:
        if w not in stoi:
            stoi[w] = len(stoi)
    return stoi


def encode_text(text: str, stoi: dict[str, int], max_len: int) -> list[int]:
    ids = [stoi.get(w, 1) for w in tokenize(text)]
    if len(ids) >= max_len:
        return ids[:max_len]
    return ids + [0] * (max_len - len(ids))


def save_vocab(path: Path, stoi: dict[str, int]) -> None:
    save_json(path, {"stoi": stoi, "vocab_size": len(stoi)})


def load_vocab(path: Path) -> dict[str, int]:
    with path.open("r", encoding="utf-8") as f:
        d = json.load(f)
    return d["stoi"]
