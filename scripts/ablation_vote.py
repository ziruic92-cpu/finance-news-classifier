"""
Late fusion 基线：三个已训模型在测试集上输出概率，算术平均后 argmax（与特征层融合对照）。
需先训练 tfidf_lr、densenet1d、nvdm_gnn。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import CountVectorizer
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


class SeqDs(Dataset):
    def __init__(self, rows: list[dict], stoi: dict[str, int], max_len: int):
        self.rows = rows
        self.stoi = stoi
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows[i]
        ids = encode_text(r["text"], self.stoi, self.max_len)
        return torch.tensor(ids, dtype=torch.long)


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

    test_rows = read_jsonl(data_dir / "splits" / "test.jsonl")
    texts = [r["text"] for r in test_rows]
    y = np.array([r["label"] for r in test_rows], dtype=int)

    # 1) TF-IDF + LR
    vec_lr = joblib.load(art / "baseline_tfidf_lr" / "tfidf_vectorizer.joblib")
    lr = joblib.load(art / "baseline_tfidf_lr" / "logistic_regression.joblib")
    Xt = vec_lr.transform(texts)
    p_lr = lr.predict_proba(Xt)

    # 2) DenseNet
    dc = cfg.get("densenet1d", {})
    max_len = int(dc.get("max_len", 256))
    ck = load_checkpoint(art / "baseline_densenet1d" / "best.pt")
    mcfg = ck["model_cfg"]
    stoi = load_vocab(Path(ck["vocab_path"]))
    vs = mcfg["vocab_size"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
        def __len__(self):
            return len(texts)

        def __getitem__(self, i):
            return torch.tensor(encode_text(texts[i], stoi, max_len), dtype=torch.long)

    loader = DataLoader(Ds(), batch_size=64, shuffle=False)
    p_dn = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = densenet(batch)
            p_dn.append(F.softmax(logits, dim=-1).cpu().numpy())
    p_dn = np.vstack(p_dn)

    # 3) NVDM+GNN
    nc = cfg.get("nvdm_gnn", {})
    bow_vec: CountVectorizer = joblib.load(art / "baseline_nvdm_gnn" / "count_vectorizer.joblib")
    bow_te = bow_vec.transform(texts).toarray().astype(np.float32)
    knn = np.load(art / "baseline_nvdm_gnn" / "knn_indices.npz")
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

    tr_rows = read_jsonl(data_dir / "splits" / "train.jsonl")
    bow_tr = bow_vec.transform([r["text"] for r in tr_rows]).toarray().astype(np.float32)
    bow_tr_t = torch.from_numpy(bow_tr)

    @torch.no_grad()
    def mus_tr_block():
        nvdm.eval()
        out = np.zeros((bow_tr.shape[0], latent_dim), dtype=np.float32)
        for s in range(0, bow_tr.shape[0], 512):
            e = min(bow_tr.shape[0], s + 512)
            x = bow_tr_t[s:e].to(device)
            out[s:e] = nvdm.encode_mu(x).cpu().numpy()
        return out

    mus_tr = mus_tr_block()
    zne_te = mus_tr[neigh_te].mean(axis=1).astype(np.float32)

    p_ng = []
    with torch.no_grad():
        for s in range(0, len(test_rows), 64):
            e = min(len(test_rows), s + 64)
            b = torch.from_numpy(bow_te[s:e]).to(device)
            zn = torch.from_numpy(zne_te[s:e]).to(device)
            logits = clf(b, zn)
            p_ng.append(F.softmax(logits, dim=-1).cpu().numpy())
    p_ng = np.vstack(p_ng)

    p_avg = (p_lr + p_dn + p_ng) / 3.0
    pred = p_avg.argmax(axis=1)
    save_metrics(ab / "vote_ensemble_metrics_test.json", compute_metrics(y, pred, num_classes=5))
    print("saved", ab / "vote_ensemble_metrics_test.json")


if __name__ == "__main__":
    main()
