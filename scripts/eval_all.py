"""汇总各 baseline / fusion 的 metrics_test.json 到 results/summary_metrics.csv。"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.paths import ensure_dir


def load_metrics(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=str, default=str(ROOT / "artifacts"))
    args = ap.parse_args()
    art = Path(args.artifacts)
    rows = [
        ("tfidf_lr", art / "baseline_tfidf_lr" / "metrics_test.json"),
        ("densenet1d", art / "baseline_densenet1d" / "metrics_test.json"),
        ("nvdm_gnn", art / "baseline_nvdm_gnn" / "metrics_test.json"),
        ("fusion", art / "fusion" / "metrics_test.json"),
        ("vote_ensemble", art / "ablation" / "vote_ensemble_metrics_test.json"),
        ("stacking_ensemble", art / "ablation" / "stacking_ensemble_metrics_test.json"),
        ("bert_fusion", art / "bert_fusion" / "metrics_test.json"),
        ("distillation", art / "distillation" / "metrics_test.json"),
        ("cross_attention_fusion", art / "cross_attention_fusion" / "metrics_test.json"),
    ]
    out_dir = ensure_dir(ROOT / "results")
    out_csv = out_dir / "summary_metrics.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model",
                "accuracy",
                "macro_f1",
                "micro_f1",
                "macro_precision",
                "macro_recall",
            ]
        )
        for name, p in rows:
            m = load_metrics(p)
            if m is None:
                w.writerow([name, "", "", "", "", ""])
                continue
            w.writerow(
                [
                    name,
                    m.get("accuracy", ""),
                    m.get("macro_f1", ""),
                    m.get("micro_f1", ""),
                    m.get("macro_precision", ""),
                    m.get("macro_recall", ""),
                ]
            )
    print("written:", out_csv)


if __name__ == "__main__":
    main()
