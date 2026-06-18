"""TF-IDF + LogisticRegression：仅在 train 上 fit 向量化器；验证集调参占位；最终 train+val 重训；测试集评估一次。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.io_util import read_jsonl
from src.metrics_util import compute_metrics, save_metrics
from src.paths import ensure_dir


def texts_labels(rows: list[dict]) -> tuple[list[str], np.ndarray]:
    return [r["text"] for r in rows], np.array([r["label"] for r in rows], dtype=int)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_dir = ROOT / cfg.get("data_dir", "data")
    art = ensure_dir(ROOT / cfg.get("artifacts_dir", "artifacts") / "baseline_tfidf_lr")
    prep_dir = ensure_dir(ROOT / cfg.get("artifacts_dir", "artifacts") / "preprocess")

    tl = cfg.get("tfidf_lr", {})
    max_features = int(tl.get("max_features", 20000))
    ng = tuple(tl.get("ngram_range", [1, 2]))
    min_df = int(tl.get("min_df", 2))
    C = float(tl.get("C", 4.0))
    max_iter = int(tl.get("max_iter", 2000))
    solver = str(tl.get("solver", "saga"))

    train_rows = read_jsonl(data_dir / "splits" / "train.jsonl")
    val_rows = read_jsonl(data_dir / "splits" / "val.jsonl")
    test_rows = read_jsonl(data_dir / "splits" / "test.jsonl")

    X_tr, y_tr = texts_labels(train_rows)
    X_va, y_va = texts_labels(val_rows)
    X_te, y_te = texts_labels(test_rows)

    vec = TfidfVectorizer(max_features=max_features, ngram_range=ng, min_df=min_df)
    X_tr_t = vec.fit_transform(X_tr)
    X_va_t = vec.transform(X_va)

    clf = LogisticRegression(
        C=C,
        max_iter=max_iter,
        solver=solver,
        n_jobs=-1,
        random_state=int(cfg.get("seed", 42)),
    )
    clf.fit(X_tr_t, y_tr)
    pred_va = clf.predict(X_va_t)
    va_f1 = f1_score(y_va, pred_va, average="macro", zero_division=0)
    save_metrics(art / "metrics_val.json", compute_metrics(y_va, pred_va, num_classes=5))

    # 课程交付常用：train+val 合并重训最终模型，测试集仅评一次
    X_trva = vec.transform(X_tr + X_va)
    y_trva = np.concatenate([y_tr, y_va], axis=0)
    clf_final = LogisticRegression(
        C=C,
        max_iter=max_iter,
        solver=solver,
        n_jobs=-1,
        random_state=int(cfg.get("seed", 42)),
    )
    clf_final.fit(X_trva, y_trva)

    joblib.dump(vec, prep_dir / "tfidf_vectorizer.joblib")
    joblib.dump(vec, art / "tfidf_vectorizer.joblib")
    joblib.dump(clf_final, art / "logistic_regression.joblib")

    X_te_t = vec.transform(X_te)
    pred_te = clf_final.predict(X_te_t)
    save_metrics(art / "metrics_test.json", compute_metrics(y_te, pred_te, num_classes=5))

    print("val macro_f1:", float(va_f1))
    print("test metrics ->", art / "metrics_test.json")
    print("saved:", art / "logistic_regression.joblib")


if __name__ == "__main__":
    main()
