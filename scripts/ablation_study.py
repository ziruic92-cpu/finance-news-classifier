import os
os.environ["HF_HOME"] = os.path.join(os.path.dirname(__file__), "..", "hf_cache")
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from tqdm import tqdm
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.io_util import read_jsonl

class SimpleDataset(Dataset):
    def __init__(self, rows, tokenizer, max_len, vec):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.vec = vec
    
    def __len__(self):
        return len(self.rows)
    
    def __getitem__(self, i):
        r = self.rows[i]
        enc = self.tokenizer(r["text"], truncation=True, max_length=self.max_len, padding="max_length", return_tensors="pt")
        tfidf = self.vec.transform([r["text"]]).toarray().astype("float32").ravel()
        return enc["input_ids"].flatten(), enc["attention_mask"].flatten(), torch.from_numpy(tfidf), torch.tensor(r["label"], dtype=torch.long)

def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for input_ids, attn_mask, tfidf, y in loader:
            logits = model(input_ids.to(device), attn_mask.to(device), tfidf.to(device))
            pred = logits.argmax(dim=-1).cpu().numpy().tolist()
            ps.extend(pred)
            ys.extend(y.numpy().tolist())
    return np.array(ys), np.array(ps)

def run_ablation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")
    
    train_rows = read_jsonl(ROOT / "data" / "splits" / "train.jsonl")
    val_rows = read_jsonl(ROOT / "data" / "splits" / "val.jsonl")
    
    tr_texts = [r["text"] for r in train_rows]
    vec = TfidfVectorizer(max_features=1000, min_df=1)
    vec.fit(tr_texts)
    
    train_ds = SimpleDataset(train_rows, tokenizer, 128, vec)
    val_ds = SimpleDataset(val_rows, tokenizer, 128, vec)
    
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    
    from src.models.bert_fusion import BertTfidfGatedFusion
    
    results = {}
    
    print("=== 消融实验1: 完整模型（门控融合）===")
    model1 = BertTfidfGatedFusion(tfidf_vocab_size=len(vec.get_feature_names_out()), num_classes=8).to(device)
    opt = torch.optim.AdamW(model1.parameters(), lr=2e-5)
    crit = nn.CrossEntropyLoss()
    
    for ep in range(5):
        model1.train()
        for input_ids, attn_mask, tfidf, y in tqdm(train_loader, desc=f"ep{ep+1}"):
            opt.zero_grad()
            logits = model1(input_ids.to(device), attn_mask.to(device), tfidf.to(device))
            loss = crit(logits, y.to(device))
            loss.backward()
            opt.step()
    
    yt, yp = evaluate(model1, val_loader, device)
    f1 = f1_score(yt, yp, average="macro")
    results["完整模型（门控融合）"] = f1
    print(f"验证集 F1: {f1:.4f}\n")
    
    print("=== 消融实验2: 简单拼接（无门控）===")
    class ConcatModel(nn.Module):
        def __init__(self, tfidf_vocab_size, num_classes):
            super().__init__()
            from transformers import BertModel
            self.bert = BertModel.from_pretrained("bert-base-chinese")
            self.tfidf_proj = nn.Linear(tfidf_vocab_size, 768)
            self.fc = nn.Linear(768 * 2, num_classes)
        
        def forward(self, input_ids, attention_mask, tfidf):
            bert_out = self.bert(input_ids, attention_mask)
            h_s = bert_out.last_hidden_state[:, 0, :]
            h_t = self.tfidf_proj(tfidf)
            h = torch.cat([h_s, h_t], dim=-1)
            return self.fc(h)
    
    model2 = ConcatModel(len(vec.get_feature_names_out()), 8).to(device)
    opt = torch.optim.AdamW(model2.parameters(), lr=2e-5)
    
    for ep in range(5):
        model2.train()
        for input_ids, attn_mask, tfidf, y in tqdm(train_loader, desc=f"ep{ep+1}"):
            opt.zero_grad()
            logits = model2(input_ids.to(device), attn_mask.to(device), tfidf.to(device))
            loss = crit(logits, y.to(device))
            loss.backward()
            opt.step()
    
    yt, yp = evaluate(model2, val_loader, device)
    f1 = f1_score(yt, yp, average="macro")
    results["简单拼接（无门控）"] = f1
    print(f"验证集 F1: {f1:.4f}\n")
    
    print("=== 消融实验3: 仅BERT（无TF-IDF）===")
    class BertOnlyModel(nn.Module):
        def __init__(self, num_classes):
            super().__init__()
            from transformers import BertModel
            self.bert = BertModel.from_pretrained("bert-base-chinese")
            self.fc = nn.Linear(768, num_classes)
        
        def forward(self, input_ids, attention_mask, tfidf=None):
            bert_out = self.bert(input_ids, attention_mask)
            h = bert_out.last_hidden_state[:, 0, :]
            return self.fc(h)
    
    model3 = BertOnlyModel(8).to(device)
    opt = torch.optim.AdamW(model3.parameters(), lr=2e-5)
    
    for ep in range(5):
        model3.train()
        for input_ids, attn_mask, tfidf, y in tqdm(train_loader, desc=f"ep{ep+1}"):
            opt.zero_grad()
            logits = model3(input_ids.to(device), attn_mask.to(device))
            loss = crit(logits, y.to(device))
            loss.backward()
            opt.step()
    
    yt, yp = evaluate(model3, val_loader, device)
    f1 = f1_score(yt, yp, average="macro")
    results["仅BERT（无TF-IDF）"] = f1
    print(f"验证集 F1: {f1:.4f}\n")
    
    print("=== 消融实验结果汇总 ===")
    for name, score in results.items():
        print(f"{name}: {score:.4f}")
    
    with open(ROOT / "results" / "ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\n结果已保存到 results/ablation_results.json")

if __name__ == "__main__":
    run_ablation()