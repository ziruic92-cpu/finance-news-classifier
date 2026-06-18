"""离线推理：加载 tfidf_vectorizer_fusion.joblib、vocab_fusion.json、fusion_best.pt，批量输出预测。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import FusionModel
from src.paths import ensure_dir
from src.text_vocab import encode_text, load_vocab
from src.torch_util import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=str, default=str(ROOT / "artifacts"))
    ap.add_argument("--input", type=str, required=True, help="jsonl: 每行 {\"text\": \"...\"} 或含 text 字段")
    ap.add_argument("--output", type=str, required=True)
    args = ap.parse_args()
    art = Path(args.artifacts)

    vec = joblib.load(art / "preprocess" / "tfidf_vectorizer_fusion.joblib")
    stoi = load_vocab(art / "preprocess" / "vocab_fusion.json")
    pack = load_checkpoint(art / "fusion" / "fusion_best.pt")
    V = int(pack["tfidf_vocab_size"])
    vs = int(pack["seq_vocab_size"])
    proj_dim = int(pack["proj_dim"])
    max_len = int(pack["max_len"])
    dk = pack["densenet_kwargs"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FusionModel(
        tfidf_vocab_size=V,
        seq_vocab_size=vs,
        num_classes=5,
        proj_dim=proj_dim,
        densenet_kwargs=dk,
    ).to(device)
    model.load_state_dict(pack["model_state_dict"])
    model.eval()

    in_path = Path(args.input)
    out_path = Path(args.output)
    ensure_dir(out_path.parent)

    with in_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row.get("text", "")
            x = vec.transform([text]).toarray().astype(np.float32).ravel()
            seq = encode_text(text, stoi, max_len)
            tf = torch.from_numpy(x).unsqueeze(0).to(device)
            sq = torch.tensor([seq], dtype=torch.long, device=device)
            with torch.no_grad():
                logits = model(tf, sq)
                prob = F.softmax(logits, dim=-1).cpu().numpy().ravel()
            pred = int(prob.argmax())
            out = {**row, "pred_label": pred, "prob": prob.tolist()}
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")

    print("written", out_path)


if __name__ == "__main__":
    main()
