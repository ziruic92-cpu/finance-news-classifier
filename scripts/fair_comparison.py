"""
公平对比实验：在同一数据集 (splits_v4) 上跑所有模型。
"""
import sys, os, json, random, csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ['HF_HOME'] = str(ROOT / 'hf_cache')
os.environ['HF_HUB_DISABLE_SYMLINKS'] = '1'
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel
from tqdm import tqdm
from collections import Counter

from src.io_util import read_jsonl, save_json
from src.metrics_util import compute_metrics, save_metrics
from src.paths import ensure_dir
from src.torch_util import EMA
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

data_dir = ROOT / 'data' / 'splits_v4'
art_out = ensure_dir(ROOT / 'artifacts' / 'bert_fusion')

train_rows = read_jsonl(data_dir / 'train.jsonl')
val_rows = read_jsonl(data_dir / 'val.jsonl')
test_rows = read_jsonl(data_dir / 'test.jsonl')
print(f'Data: train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}')

X_tr = [r['text'] for r in train_rows]
y_tr = np.array([r['label'] for r in train_rows])
X_va = [r['text'] for r in val_rows]
y_va = np.array([r['label'] for r in val_rows])
X_te = [r['text'] for r in test_rows]
y_te = np.array([r['label'] for r in test_rows])

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')

# -- Model Zoo --

class BertClassifier(nn.Module):
    def __init__(self, n_classes=8, freeze=10):
        super().__init__()
        self.bert = BertModel.from_pretrained('bert-base-chinese')
        for i, layer in enumerate(self.bert.encoder.layer):
            if i < freeze:
                for p in layer.parameters():
                    p.requires_grad = False
        for p in self.bert.embeddings.parameters():
            p.requires_grad = False
        self.head = nn.Sequential(
            nn.Linear(768, 384), nn.GELU(), nn.Dropout(0.3),
            nn.LayerNorm(384), nn.Linear(384, n_classes)
        )
        self._init()
    def _init(self):
        for n, p in self.named_parameters():
            if 'bert' in n or 'layernorm' in n.lower():
                continue
            if p.dim() >= 2: nn.init.xavier_uniform_(p, gain=0.5)
            elif p.dim() == 1: nn.init.uniform_(p, -0.1, 0.1)
    def forward(self, ids, mask):
        out = self.bert(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        cls = torch.stack([out.hidden_states[i][:, 0, :] for i in range(-4, 0)], dim=0).mean(dim=0)
        return self.head(cls)

class GateFusion(nn.Module):
    def __init__(self, tfidf_dim, n_classes=8, proj_dim=256, freeze=10):
        super().__init__()
        self.bert = BertModel.from_pretrained('bert-base-chinese')
        for i, layer in enumerate(self.bert.encoder.layer):
            if i < freeze:
                for p in layer.parameters():
                    p.requires_grad = False
        for p in self.bert.embeddings.parameters():
            p.requires_grad = False
        self.tfidf_proj = nn.Sequential(
            nn.Linear(tfidf_dim, 768), nn.GELU(), nn.LayerNorm(768)
        )
        self.gate = nn.Sequential(
            nn.Linear(1536, proj_dim), nn.GELU(),
            nn.Dropout(0.1), nn.Linear(proj_dim, 768), nn.Sigmoid()
        )
        self.classifier = nn.Sequential(
            nn.Linear(768, 384), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(384, n_classes)
        )
        self._init()
    def _init(self):
        for n, p in self.named_parameters():
            if 'bert' in n or 'layernorm' in n.lower():
                continue
            if p.dim() >= 2: nn.init.xavier_uniform_(p, gain=0.5)
            elif p.dim() == 1: nn.init.uniform_(p, -0.1, 0.1)
    def forward(self, ids, mask, tfidf_dense):
        out = self.bert(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        h_s = torch.stack([out.hidden_states[i][:, 0, :] for i in range(-4, 0)], dim=0).mean(dim=0)
        h_t = self.tfidf_proj(tfidf_dense)
        gate = self.gate(torch.cat([h_s, h_t], dim=-1))
        h = gate * h_s + (1 - gate) * h_t
        return self.classifier(h)

# -- Datasets --

class TextDS(Dataset):
    def __init__(self, rows, tokenizer, max_len=64, augment=False):
        self.rows = rows
        self.tok = tokenizer
        self.max_len = max_len
        self.augment = augment
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        text = self.rows[i]['text']
        if self.augment and random.random() < 0.5:
            chars = list(text)
            if len(chars) > 3:
                idxs = random.sample(range(len(chars)), max(1, int(len(chars) * 0.05)))
                text = ''.join(c for j, c in enumerate(chars) if j not in idxs)
        enc = self.tok(text, truncation=True, max_length=self.max_len, padding='max_length', return_tensors='pt')
        return enc['input_ids'].flatten(), enc['attention_mask'].flatten(), torch.tensor(self.rows[i]['label'])

class FusionDS(Dataset):
    def __init__(self, rows, tokenizer, vec, max_len=64, augment=False):
        self.rows = rows
        self.tok = tokenizer
        self.vec = vec
        self.max_len = max_len
        self.augment = augment
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        text = self.rows[i]['text']
        if self.augment and random.random() < 0.5:
            chars = list(text)
            if len(chars) > 3:
                idxs = random.sample(range(len(chars)), max(1, int(len(chars) * 0.05)))
                text = ''.join(c for j, c in enumerate(chars) if j not in idxs)
        enc = self.tok(text, truncation=True, max_length=self.max_len, padding='max_length', return_tensors='pt')
        tfidf = torch.from_numpy(vec.transform([text]).toarray().astype(np.float32).ravel())
        return enc['input_ids'].flatten(), enc['attention_mask'].flatten(), tfidf, torch.tensor(self.rows[i]['label'])

# -- Training utils --

def get_class_weights(rows):
    cnt = Counter(r['label'] for r in rows)
    w = np.array([1.0 / np.sqrt(max(cnt.get(i, 1), 1)) for i in range(8)])
    return torch.tensor(w / w.sum() * 8).float()

def train_loop(model, train_loader, val_loader, val_fn, epochs, lr_bert, lr_other, patience, desc):
    w = get_class_weights(train_rows).to(device)
    crit = nn.CrossEntropyLoss(weight=w)
    bert_p = [p for n, p in model.named_parameters() if p.requires_grad and 'bert' in n]
    other_p = [p for n, p in model.named_parameters() if p.requires_grad and 'bert' not in n]
    opt = torch.optim.AdamW([
        {'params': bert_p, 'lr': lr_bert},
        {'params': other_p, 'lr': lr_other}
    ], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ema = EMA(model)
    best_f1, bad = -1.0, 0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        if ep <= 3:
            s = ep / 3.0
            opt.param_groups[0]['lr'] = lr_bert * s
            opt.param_groups[1]['lr'] = lr_other * s
        pbar = tqdm(train_loader, desc=f'{desc} ep{ep:02d}')
        for batch in pbar:
            opt.zero_grad()
            loss = crit(model(*[b.to(device) for b in batch[:-1]]), batch[-1].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update()
            losses.append(loss.item())
            pbar.set_postfix(loss=f'{loss.item():.4f}')
        sch.step()
        ema.apply_shadow()
        vf1 = val_fn(model, val_loader)
        ema.restore()
        print(f'  {desc} ep{ep:02d} loss={np.mean(losses):.4f} val_f1={vf1:.4f}')
        if vf1 > best_f1:
            best_f1 = vf1
            bad = 0
            ema.apply_shadow()
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            ema.restore()
            print(f'    [BEST]')
        else:
            bad += 1
            if bad >= patience:
                print(f'    [STOP]')
                break
    return best_state, best_f1

def bert_val_fn(model, loader):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for batch in loader:
            ids, mask, y = [b.to(device) for b in batch]
            out = model(ids, mask)
            ps.extend(out.argmax(-1).cpu().tolist())
            ys.extend(y.cpu().tolist())
    return f1_score(ys, ps, average='macro', zero_division=0)

def gate_val_fn(model, loader):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for batch in loader:
            ids, mask, tfidf, y = [b.to(device) for b in batch]
            out = model(ids, mask, tfidf)
            ps.extend(out.argmax(-1).cpu().tolist())
            ys.extend(y.cpu().tolist())
    return f1_score(ys, ps, average='macro', zero_division=0)

# ============================================================
# 1. TF-IDF + LR
# ============================================================
print('\n[1/4] TF-IDF + LR ...')
vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 3), min_df=1, analyzer='char')
X_tr_t = vec.fit_transform(X_tr)
X_all = vec.transform(X_tr + X_va)
y_all = np.concatenate([y_tr, y_va])
clf = LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', random_state=seed, n_jobs=-1)
clf.fit(X_all, y_all)
lr_pred = clf.predict(vec.transform(X_te))
lr_acc = accuracy_score(y_te, lr_pred)
lr_f1 = f1_score(y_te, lr_pred, average='macro', zero_division=0)
lr_metrics = compute_metrics(y_te, lr_pred, num_classes=8)
save_metrics(ensure_dir(ROOT / 'artifacts' / 'baseline_tfidf_lr') / 'metrics_test.json', lr_metrics)
print(f'  TF-IDF+LR: acc={lr_acc:.4f} f1={lr_f1:.4f}')

# ============================================================
# 2. BERT Fine-tune
# ============================================================
print('\n[2/4] BERT Fine-tune ...')
tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
train_ds = TextDS(train_rows, tokenizer, augment=True)
val_ds = TextDS(val_rows, tokenizer, augment=False)
test_ds = TextDS(test_rows, tokenizer, augment=False)
train_ld = DataLoader(train_ds, batch_size=32, shuffle=True)
val_ld = DataLoader(val_ds, batch_size=32, shuffle=False)
test_ld = DataLoader(test_ds, batch_size=32, shuffle=False)

bert_model = BertClassifier(n_classes=8, freeze=10).to(device)
best_bert, _ = train_loop(bert_model, train_ld, val_ld, bert_val_fn, 25, 5e-5, 2e-3, 8, 'BERT')

bert_model.load_state_dict(best_bert)
bert_model.eval()
ys, ps = [], []
with torch.no_grad():
    for batch in test_ld:
        ids, mask, y = [b.to(device) for b in batch]
        out = bert_model(ids, mask)
        ps.extend(out.argmax(-1).cpu().tolist())
        ys.extend(y.cpu().tolist())
bert_acc = accuracy_score(ys, ps)
bert_f1 = f1_score(ys, ps, average='macro', zero_division=0)
bert_metrics = compute_metrics(np.array(ys), np.array(ps), num_classes=8)
print(f'  BERT Fine-tune: acc={bert_acc:.4f} f1={bert_f1:.4f}')

# ============================================================
# 3. Gate Fusion v3
# ============================================================
print('\n[3/4] Gate Fusion v3 ...')
V = len(vec.get_feature_names_out())
gate_train_ds = FusionDS(train_rows, tokenizer, vec, augment=True)
gate_val_ds = FusionDS(val_rows, tokenizer, vec, augment=False)
gate_test_ds = FusionDS(test_rows, tokenizer, vec, augment=False)
gate_train_ld = DataLoader(gate_train_ds, batch_size=32, shuffle=True)
gate_val_ld = DataLoader(gate_val_ds, batch_size=32, shuffle=False)
gate_test_ld = DataLoader(gate_test_ds, batch_size=32, shuffle=False)

gate_model = GateFusion(tfidf_dim=V, n_classes=8, freeze=10).to(device)
best_gate, _ = train_loop(gate_model, gate_train_ld, gate_val_ld, gate_val_fn, 25, 5e-5, 2e-3, 8, 'Gate')

gate_model.load_state_dict(best_gate)
gate_model.eval()
ys, ps = [], []
with torch.no_grad():
    for batch in gate_test_ld:
        ids, mask, tfidf, y = [b.to(device) for b in batch]
        out = gate_model(ids, mask, tfidf)
        ps.extend(out.argmax(-1).cpu().tolist())
        ys.extend(y.cpu().tolist())
gate_acc = accuracy_score(ys, ps)
gate_f1 = f1_score(ys, ps, average='macro', zero_division=0)
gate_metrics = compute_metrics(np.array(ys), np.array(ps), num_classes=8)
print(f'  Gate Fusion v3: acc={gate_acc:.4f} f1={gate_f1:.4f}')

# ============================================================
# 4. Calibrated Ensemble v4
# ============================================================
print('\n[4/4] Calibrated Ensemble v4 ...')
from src.models import BertTfidfLRCalibratedEnsemble

v4_model = BertTfidfLRCalibratedEnsemble(
    num_classes=8, freeze_bert_layers=10, use_layer_aggregation=True
).to(device)
v4_model.set_tfidf_lr(vec, clf)

class V4DS(Dataset):
    def __init__(self, rows, tokenizer, max_len=64, augment=False):
        self.rows = rows; self.tok = tokenizer; self.max_len = max_len; self.augment = augment
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        text = self.rows[i]['text']
        if self.augment and random.random() < 0.5:
            chars = list(text)
            if len(chars) > 3:
                idxs = random.sample(range(len(chars)), max(1, int(len(chars) * 0.05)))
                text = ''.join(c for j, c in enumerate(chars) if j not in idxs)
        enc = self.tok(text, truncation=True, max_length=self.max_len, padding='max_length', return_tensors='pt')
        return enc['input_ids'].flatten(), enc['attention_mask'].flatten(), text, torch.tensor(self.rows[i]['label'])

v4_train_ds = V4DS(train_rows, tokenizer, augment=True)
v4_val_ds = V4DS(val_rows, tokenizer, augment=False)
v4_test_ds = V4DS(test_rows, tokenizer, augment=False)
v4_train_ld = DataLoader(v4_train_ds, batch_size=32, shuffle=True)
v4_val_ld = DataLoader(v4_val_ds, batch_size=32, shuffle=False)
v4_test_ld = DataLoader(v4_test_ds, batch_size=32, shuffle=False)

# V4 eval
def v4_val_fn(model, loader):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for batch in loader:
            ids, mask, texts, y = batch
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            out = model(ids, mask, list(texts))
            ps.extend(out['logits'].argmax(-1).cpu().tolist())
            ys.extend(y.cpu().tolist())
    return f1_score(ys, ps, average='macro', zero_division=0)

best_v4, _ = train_loop(v4_model, v4_train_ld, v4_val_ld, v4_val_fn, 25, 5e-5, 2e-3, 8, 'V4')
v4_model.load_state_dict(best_v4)
v4_model.eval()
ys, ps = [], []
with torch.no_grad():
    for batch in v4_test_ld:
        ids, mask, texts, y = batch
        ids, mask, y = ids.to(device), mask.to(device), y.to(device)
        out = v4_model(ids, mask, list(texts))
        ps.extend(out['logits'].argmax(-1).cpu().tolist())
        ys.extend(y.cpu().tolist())
v4_acc = accuracy_score(ys, ps)
v4_f1 = f1_score(ys, ps, average='macro', zero_division=0)
v4_metrics = compute_metrics(np.array(ys), np.array(ps), num_classes=8)
bw = float(torch.sigmoid(v4_model.logit_temperature).item())
print(f'  Ensemble v4: acc={v4_acc:.4f} f1={v4_f1:.4f} bert_weight={bw:.3f}')

# ============================================================
# FINAL
# ============================================================
print()
print('=' * 72)
print('  [FAIR COMPARISON] All models on splits_v4 test set (n=220)')
print('=' * 72)
print(f'  {"Model":35s} | {"Acc":8s} | {"Macro F1":8s} | {"vs TF-IDF":10s}')
print(f'  {"-"*35} | {"-"*8} | {"-"*8} | {"-"*10}')
for name, acc, f1 in [
    ('TF-IDF + LR (char ngram)', lr_acc, lr_f1),
    ('BERT Fine-tune (unfreeze 2 layers)', bert_acc, bert_f1),
    ('BERT Gate Fusion v3 (original)', gate_acc, gate_f1),
    ('BERT Calibrated Ensemble v4', v4_acc, v4_f1),
]:
    delta = (acc - lr_acc) * 100
    marker = ' [BEST]' if acc == max(lr_acc, bert_acc, gate_acc, v4_acc) else ''
    print(f'  {name:35s} | {acc:.4f}   | {f1:.4f}   | {delta:+5.1f}%{marker}')
print('=' * 72)

# Save all
results = {
    'dataset': 'splits_v4',
    'train': len(train_rows), 'val': len(val_rows), 'test': len(test_rows),
    'tfidf_lr': {'acc': lr_acc, 'f1': lr_f1},
    'bert_finetune': {'acc': bert_acc, 'f1': bert_f1},
    'gate_fusion_v3': {'acc': gate_acc, 'f1': gate_f1},
    'calibrated_ensemble_v4': {'acc': v4_acc, 'f1': v4_f1, 'bert_weight': bw},
}
save_json(art_out / 'fair_comparison.json', results)
save_metrics(art_out / 'metrics_test.json', v4_metrics)
print(f'\nResults saved: {art_out}')
