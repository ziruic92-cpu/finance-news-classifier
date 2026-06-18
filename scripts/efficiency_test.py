import os
os.environ["HF_HOME"] = os.path.join(os.path.dirname(__file__), "..", "hf_cache")
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

import time
import torch
from torch.utils.data import DataLoader
import sys
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.bert_fusion import BertTfidfGatedFusion
from src.io_util import read_jsonl
from transformers import BertTokenizer

def efficiency_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    vec = joblib.load(ROOT / "artifacts" / "preprocess" / "tfidf_vectorizer_bert.joblib")
    tfidf_vocab_size = len(vec.get_feature_names_out())
    
    model = BertTfidfGatedFusion(tfidf_vocab_size=tfidf_vocab_size, num_classes=5)
    model.load_state_dict(torch.load(ROOT / "artifacts" / "bert_fusion" / "bert_fusion_best.pt", map_location=device)["model_state_dict"])
    model.to(device)
    model.eval()
    
    test_rows = read_jsonl(ROOT / "data" / "splits" / "test.jsonl")
    tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")
    
    class TestDataset(torch.utils.data.Dataset):
        def __len__(self): return len(test_rows)
        def __getitem__(self, i):
            r = test_rows[i]
            enc = tokenizer(r["text"], truncation=True, max_length=128, padding="max_length", return_tensors="pt")
            tfidf = vec.transform([r["text"]]).toarray().astype("float32").ravel()
            return enc["input_ids"].flatten(), enc["attention_mask"].flatten(), torch.from_numpy(tfidf)
    
    loader = DataLoader(TestDataset(), batch_size=32, num_workers=0)
    
    with torch.no_grad():
        for input_ids, attn_mask, tfidf in loader:
            model(input_ids.to(device), attn_mask.to(device), tfidf.to(device))
            break
    
    start = time.time()
    total = 0
    with torch.no_grad():
        for input_ids, attn_mask, tfidf in loader:
            model(input_ids.to(device), attn_mask.to(device), tfidf.to(device))
            total += len(input_ids)
    elapsed = time.time() - start
    
    print(f"Throughput: {total/elapsed:.2f} samples/s")
    print(f"Latency: {(elapsed/total)*1000:.2f} ms/sample")
    if torch.cuda.is_available():
        print(f"GPU Memory: {torch.cuda.memory_allocated(device)/1024**2:.2f} MB")

if __name__ == "__main__":
    efficiency_test()