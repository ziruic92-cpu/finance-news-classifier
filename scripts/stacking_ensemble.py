"""Stacking集成策略：第一层使用基模型输出概率，第二层使用元分类器进行最终预测。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.io_util import read_jsonl
from src.metrics_util import compute_metrics, save_metrics
from src.models import DenseNet1DText, GraphAgg, NVDM, NVDMGNNClassifier
from src.paths import ensure_dir
from src.text_vocab import encode_text, load_vocab
from src.torch_util import load_checkpoint


def get_lr_probs(vec, lr, texts):
    X = vec.transform(texts)
    return lr.predict_proba(X)


def get_densenet_probs(model, loader, device):
    model.eval()
    probs = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            probs.append(F.softmax(logits, dim=-1).cpu().numpy())
    return np.vstack(probs)


def get_nvdm_gnn_probs(clf, bow_te, zne_te, device, batch_size=64):
    clf.eval()
    probs = []
    with torch.no_grad():
        for s in range(0, bow_te.shape[0], batch_size):
            e = min(bow_te.shape[0], s + batch_size)
            b = torch.from_numpy(bow_te[s:e]).to(device)
            zn = torch.from_numpy(zne_te[s:e]).to(device)
            logits = clf(b, zn)
            probs.append(F.softmax(logits, dim=-1).cpu().numpy())
    return np.vstack(probs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_dir = ROOT / cfg.get("data_dir", "data")
    art = Path(cfg.get("artifacts_dir", "artifacts"))
    if not art.is_absolute():
        art = ROOT / art
    ab = ensure_dir(art / "ablation")

    train_rows = read_jsonl(data_dir / "splits" / "train.jsonl")
    val_rows = read_jsonl(data_dir / "splits" / "val.jsonl")
    test_rows = read_jsonl(data_dir / "splits" / "test.jsonl")

    train_texts = [r["text"] for r in train_rows]
    val_texts = [r["text"] for r in val_rows]
    test_texts = [r["text"] for r in test_rows]
    
    y_train = np.array([r["label"] for r in train_rows], dtype=int)
    y_val = np.array([r["label"] for r in val_rows], dtype=int)
    y_test = np.array([r["label"] for r in test_rows], dtype=int)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vec_lr = joblib.load(art / "baseline_tfidf_lr" / "tfidf_vectorizer.joblib")
    lr = joblib.load(art / "baseline_tfidf_lr" / "logistic_regression.joblib")

    p_lr_train = get_lr_probs(vec_lr, lr, train_texts)
    p_lr_val = get_lr_probs(vec_lr, lr, val_texts)
    p_lr_test = get_lr_probs(vec_lr, lr, test_texts)

    dc = cfg.get("densenet1d", {})
    max_len = int(dc.get("max_len", 256))
    ck = load_checkpoint(art / "baseline_densenet1d" / "best.pt")
    mcfg = ck["model_cfg"]
    stoi = load_vocab(Path(ck["vocab_path"]))
    vs = mcfg["vocab_size"]

    densenet = DenseNet1DText(
        vocab_size=vs,
        num_classes=5,
        embed_dim=int(mcfg["embed_dim"]),
        growth_rate=int(mcfg["growth_rate"]),
        block_layers=tuple(mcfg["block_layers"]),
    )
    densenet.load_state_dict(ck["model_state_dict"])
    densenet.to(device).eval()

    class Ds(Dataset):
        def __init__(self, texts):
            self.texts = texts
        def __len__(self):
            return len(self.texts)
        def __getitem__(self, i):
            return torch.tensor(encode_text(self.texts[i], stoi, max_len), dtype=torch.long)

    train_loader = DataLoader(Ds(train_texts), batch_size=64, shuffle=False)
    val_loader = DataLoader(Ds(val_texts), batch_size=64, shuffle=False)
    test_loader = DataLoader(Ds(test_texts), batch_size=64, shuffle=False)

    p_dn_train = get_densenet_probs(densenet, train_loader, device)
    p_dn_val = get_densenet_probs(densenet, val_loader, device)
    p_dn_test = get_densenet_probs(densenet, test_loader, device)

    nc = cfg.get("nvdm_gnn", {})
    bow_vec: CountVectorizer = joblib.load(art / "baseline_nvdm_gnn" / "count_vectorizer.joblib")
    bow_tr = bow_vec.transform(train_texts).toarray().astype(np.float32)
    bow_val = bow_vec.transform(val_texts).toarray().astype(np.float32)
    bow_te = bow_vec.transform(test_texts).toarray().astype(np.float32)

    knn = np.load(art / "baseline_nvdm_gnn" / "knn_indices.npz")
    neigh_tr = knn["train"]
    neigh_val = knn["val"]
    neigh_te = knn["test"]

    pack = load_checkpoint(art / "baseline_nvdm_gnn" / "nvdm_gnn_best.pt")
    vocab_size = int(pack["vocab_size"])
    latent_dim = int(pack["latent_dim"])
    hidden_dim = int(pack.get("hidden_dim", 256))
    clf_h = int(pack["clf_hidden"])

    nvdm = NVDM(vocab_size=vocab_size, latent_dim=latent_dim, hidden_dim=hidden_dim).to(device)
    agg = GraphAgg(latent_dim=latent_dim, hidden=clf_h, num_classes=5).to(device)
    clf = NVDMGNNClassifier(nvdm=nvdm, graph_agg=agg).to(device)
    nvdm.load_state_dict(pack["nvdm"])
    agg.load_state_dict(pack["graph_agg"])
    clf.eval()

    @torch.no_grad()
    def get_mus(bow_data):
        nvdm.eval()
        out = np.zeros((bow_data.shape[0], latent_dim), dtype=np.float32)
        for s in range(0, bow_data.shape[0], 512):
            e = min(bow_data.shape[0], s + 512)
            x = torch.from_numpy(bow_data[s:e]).to(device)
            out[s:e] = nvdm.encode_mu(x).cpu().numpy()
        return out

    mus_tr = get_mus(bow_tr)
    zne_tr = mus_tr[neigh_tr].mean(axis=1).astype(np.float32)
    zne_val = mus_tr[neigh_val].mean(axis=1).astype(np.float32)
    zne_te = mus_tr[neigh_te].mean(axis=1).astype(np.float32)

    p_ng_train = get_nvdm_gnn_probs(clf, bow_tr, zne_tr, device)
    p_ng_val = get_nvdm_gnn_probs(clf, bow_val, zne_val, device)
    p_ng_test = get_nvdm_gnn_probs(clf, bow_te, zne_te, device)

    X_train = np.hstack([p_lr_train, p_dn_train, p_ng_train])
    X_val = np.hstack([p_lr_val, p_dn_val, p_ng_val])
    X_test = np.hstack([p_lr_test, p_dn_test, p_ng_test])

    meta_clf = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation='relu',
        solver='adam',
        alpha=0.001,
        max_iter=500,
        random_state=42,
    )

    X_train_full = np.vstack([X_train, X_val])
    y_train_full = np.hstack([y_train, y_val])
    meta_clf.fit(X_train_full, y_train_full)

    pred = meta_clf.predict(X_test)
    metrics = compute_metrics(y_test, pred, num_classes=5)
    save_metrics(ab / "stacking_ensemble_metrics_test.json", metrics)
    print("Stacking ensemble results saved to", ab / "stacking_ensemble_metrics_test.json")
    print(f"Accuracy: {metrics['accuracy']:.4f}, Macro F1: {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()