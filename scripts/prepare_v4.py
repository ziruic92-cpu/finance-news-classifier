"""
准备 v4 数据集：合并当前 splits + cleaned_v3_refined，去重，重平衡，重划分。

步骤:
  1. 加载当前 splits (train+val+test) + cleaned_v3_refined
  2. 基于 text 去重（优先保留 cleaned_v3_refined 的标签，因为有更多真实数据）
  3. 类别平衡: label 6 downsampling, 保留所有少数类
  4. 70/15/15 分层 split
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.io_util import read_jsonl, write_jsonl


def main():
    data_dir = ROOT / "data"
    out_dir = data_dir / "splits_v4"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. 加载所有数据 ──
    all_rows = []

    # 当前 splits (v3)
    current_splits = ["train", "val", "test"]
    for split in current_splits:
        path = data_dir / "splits" / f"{split}.jsonl"
        rows = read_jsonl(path)
        for r in rows:
            r["_origin"] = f"v3_{split}"
        all_rows.extend(rows)
        print(f"  v3 {split}: {len(rows)}")

    # cleaned_v3_refined (1470 条)
    cleaned_path = data_dir / "v2.0" / "cleaned" / "cleaned_v3_refined.jsonl"
    cleaned_rows = read_jsonl(cleaned_path)
    for r in cleaned_rows:
        r["_origin"] = "cleaned_v3_refined"
    all_rows.extend(cleaned_rows)
    print(f"  cleaned_v3_refined: {len(cleaned_rows)}")

    print(f"\n  合并后总数: {len(all_rows)}")

    # ── 2. 去重 ──
    seen = {}
    dup_count = 0
    for r in all_rows:
        text = r["text"].strip()
        if text in seen:
            dup_count += 1
            # 如果 cleaned_v3_refined 有标签，优先保留
            existing = seen[text]
            if r["_origin"] == "cleaned_v3_refined" and existing["_origin"] != "cleaned_v3_refined":
                seen[text] = r
            elif r["label"] >= 0 and existing.get("label", -1) < 0:
                seen[text] = r
        else:
            seen[text] = r

    unique_rows = list(seen.values())
    print(f"  去重后: {len(unique_rows)} (去除 {dup_count} 条)")

    # ── 3. 类别分布分析 ──
    label_counts = Counter(r["label"] for r in unique_rows)
    print(f"\n  去重后类别分布:")
    for k in sorted(label_counts.keys()):
        print(f"    label {k}: {label_counts[k]}")

    # ── 4. 平衡策略 ──
    # 目标: 每类 80-300，label 6 (理财) 从 ~1000 downsampling 到 300
    MAX_PER_CLASS = 300
    MIN_PER_CLASS = 80

    from collections import defaultdict
    by_label = defaultdict(list)
    for r in unique_rows:
        by_label[r["label"]].append(r)

    balanced = []
    rng = np.random.RandomState(42)

    for label, rows in sorted(by_label.items()):
        n = len(rows)
        if n > MAX_PER_CLASS:
            # Downsample，但优先保留真实数据
            real_rows = [r for r in rows if r.get("source", "") in ("crawled", "crawled_raw", "crawled_v2", "disambig_refined")]
            other_rows = [r for r in rows if r not in real_rows]
            # 尽量保留全部真实数据
            selected = real_rows[:MAX_PER_CLASS]
            remaining = MAX_PER_CLASS - len(selected)
            if remaining > 0:
                rng.shuffle(other_rows)
                selected.extend(other_rows[:remaining])
            balanced.extend(selected)
            print(f"  label {label}: {n} -> {len(selected)} (真实={len(real_rows[:MAX_PER_CLASS])}, 其他={min(remaining, len(other_rows))})")
        else:
            balanced.extend(rows)
            print(f"  label {label}: {n} (保留全部)")

    # 重新统计
    final_counts = Counter(r["label"] for r in balanced)
    print(f"\n  平衡后: {len(balanced)} 条")
    for k in sorted(final_counts.keys()):
        print(f"    label {k}: {final_counts[k]}")

    # ── 5. 分层划分 ──
    labels = np.array([r["label"] for r in balanced])

    # 先分出 test (15%)
    train_val, test = train_test_split(
        balanced, test_size=0.15, random_state=42, stratify=labels
    )

    # 再从 train_val 分出 val (15% of total ≈ 0.176 of train_val)
    tv_labels = np.array([r["label"] for r in train_val])
    train, val = train_test_split(
        train_val, test_size=0.176, random_state=42, stratify=tv_labels
    )

    # 去掉内部标记字段
    for rows in [train, val, test]:
        for r in rows:
            r.pop("_origin", None)

    print(f"\n  最终划分: train={len(train)} val={len(val)} test={len(test)}")

    for split_name, rows in [("train", train), ("val", val), ("test", test)]:
        counts = Counter(r["label"] for r in rows)
        print(f"  {split_name}: {len(rows)}")
        for k in sorted(counts.keys()):
            print(f"    label {k}: {counts[k]}")

    # ── 6. 写入 ──
    for split_name, rows in [("train", train), ("val", val), ("test", test)]:
        path = out_dir / f"{split_name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  写入: {path}")

    print(f"\n  [DONE] v4 数据集准备完成: {out_dir}")


if __name__ == "__main__":
    main()
