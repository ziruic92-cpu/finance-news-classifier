"""
下载 sklearn 20 Newsgroups 指定 6 个新闻组，合并为 5 类科技标签；
划分 train/val/test = 70/15/15 分层；输出 jsonl 与 label_map.json。
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_constants import CLASS_NAMES, RAW_CATEGORIES, RAW_TO_LABEL_ID
from src.io_util import save_json, write_jsonl
from src.paths import ensure_dir
from src.preprocess import clean_text


def stable_id(text: str, raw_target: str) -> str:
    h = hashlib.sha256((raw_target + "\n" + text).encode("utf-8", errors="ignore")).hexdigest()[:16]
    return h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    prep = cfg.get("prepare", {})
    tr = float(prep.get("train_ratio", 0.7))
    va = float(prep.get("val_ratio", 0.15))
    te = float(prep.get("test_ratio", 0.15))
    assert abs(tr + va + te - 1.0) < 1e-6

    data_dir = ROOT / cfg.get("data_dir", "data")
    split_dir = ensure_dir(data_dir / "splits")

    bunch = fetch_20newsgroups(
        subset="all",
        categories=RAW_CATEGORIES,
        remove=("headers", "footers", "quotes"),
        shuffle=True,
        random_state=seed,
    )

    texts_raw = bunch.data
    raw_names = [bunch.target_names[t] for t in bunch.target]
    rows = []
    seen = set()
    for t, name in zip(texts_raw, raw_names):
        text = clean_text(t, lowercase=True)
        if len(text) < 10:
            continue
        key = text
        if key in seen:
            continue
        seen.add(key)
        lid = RAW_TO_LABEL_ID[name]
        rows.append(
            {
                "id": stable_id(text, name),
                "text": text,
                "label": int(lid),
                "raw_group": name,
            }
        )

    n = len(rows)
    if n < 5700:
        print(f"警告: 去重后样本数 {n}，低于 5700。可去掉 remove 参数或放宽 min 长度以增多样本。")

    labels = np.array([r["label"] for r in rows], dtype=int)
    # 先 train vs temp
    idx = np.arange(n)
    tr_idx, temp_idx, y_tr, y_temp = train_test_split(
        idx, labels, test_size=(1 - tr), random_state=seed, stratify=labels
    )
    # temp -> val / test
    val_ratio_in_temp = va / (va + te)
    va_idx, te_idx, _, _ = train_test_split(
        temp_idx,
        y_temp,
        test_size=(1 - val_ratio_in_temp),
        random_state=seed,
        stratify=y_temp,
    )

    def subset(idxs: np.ndarray) -> list[dict]:
        return [rows[int(i)] for i in idxs]

    write_jsonl(split_dir / "train.jsonl", subset(tr_idx))
    write_jsonl(split_dir / "val.jsonl", subset(va_idx))
    write_jsonl(split_dir / "test.jsonl", subset(te_idx))

    label_map = {"classes": CLASS_NAMES, "num_classes": len(CLASS_NAMES)}
    save_json(data_dir / "label_map.json", label_map)

    print(f"总样本(去重后): {n}")
    print(f"train: {len(tr_idx)}, val: {len(va_idx)}, test: {len(te_idx)}")
    print(f"已写入: {split_dir}")


if __name__ == "__main__":
    main()
