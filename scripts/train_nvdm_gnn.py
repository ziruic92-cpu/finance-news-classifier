"""
NVDM 词袋预训练 + 基于训练集 bow 的 kNN 邻居聚合（一阶均值）+ MLP 分类头。
邻居索引仅指向训练文档；验证/测试样本的邻居也在训练集中。
每个分类 epoch 开始用当前 NVDM 重新计算 mu 与邻居聚合（写实：图特征随编码器更新）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, Dataset
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.io_util import read_jsonl, save_json
from src.metrics_util import compute_metrics, save_metrics
from src.models import GraphAgg, NVDM, NVDMGNNClassifier
from src.paths import ensure_dir


class BowDataset(Dataset):
    def __init__(self, bow: np.ndarray, z_neigh: np.ndarray, y: np.ndarray):
        self.bow = bow.astype(np.float32)
        self.z_neigh = z_neigh.astype(np.float32)
        self.y = y.astype(np.int64)

    def __len__(self) -> int:
        return self.bow.shape[0]

    def __getitem__(self, i: int):
        return (
            torch.from_numpy(self.bow[i]),
            torch.from_numpy(self.z_neigh[i]),
            torch.tensor(self.y[i], dtype=torch.long),
        )


def build_bow_vectorizer(train_texts: list[str], max_features: int) -> CountVectorizer:
    return CountVectorizer(max_features=max_features, min_df=2).fit(train_texts)


def texts_labels(rows: list[dict]) -> tuple[list[str], np.ndarray]:
    return [r["text"] for r in rows], np.array([r["label"] for r in rows], dtype=int)


def train_nvdm_model(
    model: NVDM,
    bow_tr: np.ndarray,
    device: torch.device,
    epochs: int,
    lr: float,
    batch_size: int,
) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = bow_tr.shape[0]
    idx = np.arange(n)
    model.train()
    for ep in range(1, epochs + 1):
        np.random.shuffle(idx)
        losses = []
        for start in range(0, n, batch_size):
            batch = idx[start : start + batch_size]
            x = torch.from_numpy(bow_tr[batch].astype(np.float32)).to(device)
            opt.zero_grad()
            logits, mu, logvar = model(x)
            loss = NVDM.loss_components(x, logits, mu, logvar)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(f"NVDM epoch {ep} loss={float(np.mean(losses)):.4f}")


def simpler_knn(bow_tr: np.ndarray, bow_q: np.ndarray, k: int, is_train_query: bool) -> np.ndarray:
    n_neighbors = k + 1 if is_train_query else k
    nn_model = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine", algorithm="brute")
    nn_model.fit(bow_tr)
    _, ind = nn_model.kneighbors(bow_q, return_distance=True)
    if is_train_query:
        return ind[:, 1 : k + 1].astype(np.int64)
    return ind[:, :k].astype(np.int64)


@torch.no_grad()
def mus_train_block(nvdm: NVDM, bow_tr: torch.Tensor, device: torch.device, batch_size: int = 512) -> np.ndarray:
    nvdm.eval()
    n = bow_tr.shape[0]
    out = np.zeros((n, nvdm.latent_dim), dtype=np.float32)
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        x = bow_tr[s:e].to(device)
        out[s:e] = nvdm.encode_mu(x).cpu().numpy()
    return out


def neighbor_means_from_mus(mus_tr: np.ndarray, neigh: np.ndarray) -> np.ndarray:
    """neigh: (N, k) 下标指向 train 文档 0..ntr-1"""
    return mus_tr[neigh].mean(axis=1).astype(np.float32)


@torch.no_grad()
def evaluate_clf(
    model: NVDMGNNClassifier,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for bow, zn, y in loader:
        bow = bow.to(device)
        zn = zn.to(device)
        logits = model(bow, zn)
        pred = logits.argmax(dim=-1).cpu().numpy().tolist()
        ps.extend(pred)
        ys.extend(y.numpy().tolist())
    return np.array(ys, dtype=int), np.array(ps, dtype=int)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    nc = cfg.get("nvdm_gnn", {})
    bow_max = int(nc.get("bow_max_features", 4000))
    latent_dim = int(nc.get("latent_dim", 64))
    hidden_dim = int(nc.get("hidden_dim", 256))
    nvdm_epochs = int(nc.get("nvdm_epochs", 30))
    nvdm_lr = float(nc.get("nvdm_lr", 1e-3))
    knn_k = int(nc.get("knn_k", 12))
    clf_hidden = int(nc.get("clf_hidden", 128))
    clf_epochs = int(nc.get("clf_epochs", 50))
    clf_lr = float(nc.get("clf_lr", 1e-3))
    batch_size = int(nc.get("batch_size", 64))
    patience = int(nc.get("patience", 8))

    data_dir = ROOT / cfg.get("data_dir", "data")
    art = ensure_dir(ROOT / cfg.get("artifacts_dir", "artifacts") / "baseline_nvdm_gnn")

    train_rows = read_jsonl(data_dir / "splits" / "train.jsonl")
    val_rows = read_jsonl(data_dir / "splits" / "val.jsonl")
    test_rows = read_jsonl(data_dir / "splits" / "test.jsonl")

    tr_t, y_tr = texts_labels(train_rows)
    va_t, y_va = texts_labels(val_rows)
    te_t, y_te = texts_labels(test_rows)

    vec = build_bow_vectorizer(tr_t, bow_max)
    bow_tr = vec.transform(tr_t).toarray().astype(np.float32)
    bow_va = vec.transform(va_t).toarray().astype(np.float32)
    bow_te = vec.transform(te_t).toarray().astype(np.float32)

    joblib.dump(vec, art / "count_vectorizer.joblib")

    neigh_tr = simpler_knn(bow_tr, bow_tr, knn_k, is_train_query=True)
    neigh_va = simpler_knn(bow_tr, bow_va, knn_k, is_train_query=False)
    neigh_te = simpler_knn(bow_tr, bow_te, knn_k, is_train_query=False)

    np.savez_compressed(art / "knn_indices.npz", train=neigh_tr, val=neigh_va, test=neigh_te)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_size = bow_tr.shape[1]
    bow_tr_t = torch.from_numpy(bow_tr)

    nvdm = NVDM(vocab_size=vocab_size, latent_dim=latent_dim, hidden_dim=hidden_dim).to(device)
    train_nvdm_model(nvdm, bow_tr, device, epochs=nvdm_epochs, lr=nvdm_lr, batch_size=batch_size)
    torch.save(
        {"state_dict": nvdm.state_dict(), "vocab_size": vocab_size, "latent_dim": latent_dim},
        art / "nvdm_encoder.pt",
    )

    graph_agg = GraphAgg(latent_dim=latent_dim, hidden=clf_hidden, num_classes=5).to(device)
    clf = NVDMGNNClassifier(nvdm=nvdm, graph_agg=graph_agg).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=clf_lr)
    crit = nn.CrossEntropyLoss()

    best = -1.0
    bad = 0
    best_sd = None

    for ep in range(1, clf_epochs + 1):
        mus_tr = mus_train_block(nvdm, bow_tr_t, device)
        zne_tr = neighbor_means_from_mus(mus_tr, neigh_tr)
        zne_va = neighbor_means_from_mus(mus_tr, neigh_va)
        zne_te = neighbor_means_from_mus(mus_tr, neigh_te)

        clf.train()

        train_loader = DataLoader(
            BowDataset(bow_tr, zne_tr, y_tr), batch_size=batch_size, shuffle=True
        )
        val_loader = DataLoader(BowDataset(bow_va, zne_va, y_va), batch_size=batch_size, shuffle=False)

        for bow, zn, y in tqdm(train_loader, desc=f"clf ep{ep}"):
            bow = bow.to(device)
            zn = zn.to(device).detach()
            y = y.to(device)
            opt.zero_grad()
            logits = clf(bow, zn)
            loss = crit(logits, y)
            loss.backward()
            opt.step()

        yt, yp = evaluate_clf(clf, val_loader, device)
        vf1 = f1_score(yt, yp, average="macro", zero_division=0)
        print(f"clf epoch {ep} val_macro_f1={vf1:.4f}")
        if vf1 > best:
            best = vf1
            bad = 0
            best_sd = {
                "nvdm": {k: v.cpu().clone() for k, v in nvdm.state_dict().items()},
                "agg": {k: v.cpu().clone() for k, v in graph_agg.state_dict().items()},
            }
        else:
            bad += 1
            if bad >= patience:
                print("early stopping clf")
                break

    if best_sd:
        nvdm.load_state_dict(best_sd["nvdm"])
        graph_agg.load_state_dict(best_sd["agg"])

    torch.save(
        {
            "nvdm": nvdm.state_dict(),
            "graph_agg": graph_agg.state_dict(),
            "vocab_size": vocab_size,
            "latent_dim": latent_dim,
            "hidden_dim": hidden_dim,
            "clf_hidden": clf_hidden,
            "knn_k": knn_k,
        },
        art / "nvdm_gnn_best.pt",
    )
    save_json(
        art / "hparams.json",
        {
            "bow_max_features": bow_max,
            "latent_dim": latent_dim,
            "knn_k": knn_k,
            "seed": seed,
        },
    )

    # 最终测试：用最优权重重算邻居聚合
    nvdm.eval()
    mus_tr = mus_train_block(nvdm, bow_tr_t, device)
    zne_te = neighbor_means_from_mus(mus_tr, neigh_te)
    test_loader = DataLoader(BowDataset(bow_te, zne_te, y_te), batch_size=batch_size, shuffle=False)
    yt, yp = evaluate_clf(clf, test_loader, device)
    save_metrics(art / "metrics_test.json", compute_metrics(yt, yp, num_classes=5))
    print("test ->", art / "metrics_test.json")


if __name__ == "__main__":
    main()
