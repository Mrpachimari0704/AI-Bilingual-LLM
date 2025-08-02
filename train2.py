# coding=utf-8
# manual_transformer_linguistic.py
# ---------------------------------------------------------
# Manual Transformer for Chinese/English sentiment & intensity 12-class classification + linguistic visualization
import os, random, math, numpy as np, pandas as pd, torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, accuracy_score,
                             precision_recall_fscore_support, confusion_matrix)
from sklearn.manifold import TSNE
from tqdm.auto import tqdm
import matplotlib.pyplot as plt; import seaborn as sns; sns.set(style="whitegrid")

SEED, BATCH_SIZE, NUM_EPOCHS = 42, 32, 200
MAX_LEN, D_MODEL, NUM_HEADS  = 128, 256, 8
FF_DIM, NUM_LAYERS, DROPOUT  = 256, 4, 0.1
LR           = 1e-3
DATA_PATH    = "./data.csv"
ENCODING     = "gbk"
PLOTS_DIR    = "./plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("[Loading data] ...")
df = pd.read_csv(DATA_PATH, encoding=ENCODING, names=["label", "text"], skiprows=1)
df["label"] = df["label"].astype(int)

texts, labels = df["text"].tolist(), df["label"].tolist()

print("[Building character vocabulary] ...")
special = ["[PAD]", "[UNK]"]
vocab = set(ch for tx in texts for ch in tx)
idx2ch = special + sorted(vocab)
ch2idx = {c: i for i, c in enumerate(idx2ch)}
PAD_IDX, UNK_IDX, VOCAB_SIZE = 0, 1, len(idx2ch)
print(f"Vocabulary size: {VOCAB_SIZE}")

def encode(txt):
    ids = [ch2idx.get(ch, UNK_IDX) for ch in txt[:MAX_LEN]]
    return ids + [PAD_IDX] * (MAX_LEN - len(ids))

encoded = [encode(t) for t in texts]

X_tr, X_te, y_tr, y_te = train_test_split(
    encoded, labels, test_size=0.2, random_state=SEED, stratify=labels)

class DS(torch.utils.data.Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

train_loader = torch.utils.data.DataLoader(
    DS(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True)
test_loader  = torch.utils.data.DataLoader(
    DS(X_te, y_te), batch_size=BATCH_SIZE, shuffle=False)

class PositionalEncoding(torch.nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x): return x + self.pe[:, :x.size(1)]

class MHSA(torch.nn.Module):
    def __init__(self, d_model, n_heads, drop=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k, self.h = d_model // n_heads, n_heads
        self.qkv = torch.nn.Linear(d_model, d_model * 3)
        self.out = torch.nn.Linear(d_model, d_model)
        self.drop = torch.nn.Dropout(drop)
        self.last_attn = None
    def forward(self, x, mask=None):
        B, S, _ = x.shape
        qkv = self.qkv(x).reshape(B, S, 3, self.h, self.d_k).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None: attn = attn.masked_fill(~mask, -1e9)
        attn = torch.softmax(attn, dim=-1)
        self.last_attn = attn.detach().cpu()
        attn = self.drop(attn)
        ctx = (attn @ v).transpose(1, 2).reshape(B, S, -1)
        return self.out(ctx)

class EncoderLayer(torch.nn.Module):
    def __init__(self, d_model, n_heads, d_ff, drop):
        super().__init__()
        self.mha  = MHSA(d_model, n_heads, drop)
        self.ffn  = torch.nn.Sequential(
            torch.nn.Linear(d_model, d_ff), torch.nn.ReLU(),
            torch.nn.Linear(d_ff, d_model))
        self.norm1 = torch.nn.LayerNorm(d_model)
        self.norm2 = torch.nn.LayerNorm(d_model)
        self.drop = torch.nn.Dropout(drop)
    def forward(self, x, mask):
        x = x + self.drop(self.mha(self.norm1(x), mask))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x

class Encoder(torch.nn.Module):
    def __init__(self, l, d, h, f, drop):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [EncoderLayer(d, h, f, drop) for _ in range(l)])
    def forward(self, x, mask):
        for lyr in self.layers: x = lyr(x, mask)
        return x

class TransformerCLS(torch.nn.Module):
    def __init__(self, vocab, num_cls):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, D_MODEL, padding_idx=PAD_IDX)
        self.pos   = PositionalEncoding(D_MODEL, MAX_LEN)
        self.enc   = Encoder(NUM_LAYERS, D_MODEL, NUM_HEADS, FF_DIM, DROPOUT)
        self.pool  = torch.nn.AdaptiveAvgPool1d(1)
        self.fc    = torch.nn.Linear(D_MODEL, num_cls)
        self.drop  = torch.nn.Dropout(DROPOUT)
    def forward(self, x):
        mask = (x != PAD_IDX).unsqueeze(1).unsqueeze(2)
        h = self.pos(self.embed(x) * math.sqrt(D_MODEL))
        h = self.enc(h, mask)
        vec = self.pool(h.transpose(1, 2)).squeeze(-1)
        return self.fc(self.drop(vec)), h

model = TransformerCLS(VOCAB_SIZE, 12).to(device)
print(f"Total parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f} M")

criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

train_losses, val_losses, val_f1s = [], [], []

def evaluate(loader):
    model.eval()
    preds, golds = [], []
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits, _ = model(X)
            preds.extend(torch.argmax(logits, 1).cpu().numpy())
            golds.extend(y.cpu().numpy())
    acc = accuracy_score(golds, preds)
    p, r, f, _ = precision_recall_fscore_support(
        golds, preds, average="weighted", zero_division=0)
    return acc, p, r, f, golds, preds

for epoch in range(1, NUM_EPOCHS + 1):
    model.train(); epoch_loss = 0
    loop = tqdm(train_loader, desc=f"Epoch {epoch}/{NUM_EPOCHS}")
    for X, y in loop:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        logits, _ = model(X)
        loss = criterion(logits, y)
        loss.backward(); optimizer.step()
        epoch_loss += loss.item(); loop.set_postfix(loss=loss.item())
    train_losses.append(epoch_loss / len(train_loader))

    acc, p, r, f, _, _ = evaluate(test_loader)
    val_losses.append(criterion(model(torch.tensor(X_te[:BATCH_SIZE]).to(device))[0],
                                torch.tensor(y_te[:BATCH_SIZE]).to(device)).item())
    val_f1s.append(f)
    print(f"Validation -> Accuracy {acc:.4f}  F1 {f:.4f}")

acc, p, r, f, y_true, y_pred = evaluate(test_loader)
print("\nFinal metrics:")
print(f"Accuracy : {acc:.4f}\nPrecision: {p:.4f}\nRecall   : {r:.4f}\nF1-score : {f:.4f}")
print("Classification Report:\n", classification_report(y_true, y_pred, digits=4))

plt.figure(figsize=(6, 4))
plt.plot(train_losses, label="Train Loss"); plt.plot(val_losses, label="Validation Loss")
plt.legend(); plt.title("Loss Curve"); plt.xlabel("Epoch")
plt.savefig(f"{PLOTS_DIR}/01_loss_curve.png"); plt.close()

plt.figure(figsize=(6, 4))
plt.plot(val_f1s, label="Validation F1", color="green")
plt.legend(); plt.title("Validation F1 Score"); plt.xlabel("Epoch")
plt.savefig(f"{PLOTS_DIR}/02_val_f1.png"); plt.close()

cm = confusion_matrix(y_true, y_pred, labels=range(12))
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion Matrix")
plt.savefig(f"{PLOTS_DIR}/03_confusion_matrix.png"); plt.close()

metrics = precision_recall_fscore_support(y_true, y_pred, labels=range(12), zero_division=0)
prec_cls, rec_cls, f1_cls = metrics[0], metrics[1], metrics[2]
labels_x = [str(i) for i in range(12)]
x = np.arange(12)
plt.figure(figsize=(8, 4))
plt.bar(x - 0.25, prec_cls, width=0.25, label="Precision")
plt.bar(x, rec_cls, width=0.25, label="Recall")
plt.bar(x + 0.25, f1_cls, width=0.25, label="F1")
plt.xticks(x, labels_x); plt.ylim(0, 1)
plt.legend(); plt.title("Per-class Metrics")
plt.savefig(f"{PLOTS_DIR}/04_perclass_metrics.png"); plt.close()

print("[t-SNE visualization] ...")
model.eval(); sent_vecs, lbls = [], []
with torch.no_grad():
    for X, y in tqdm(test_loader):
        _, h = model(X.to(device))
        vec = h.mean(1).cpu().numpy()
        sent_vecs.append(vec); lbls.extend(y.numpy())
sent_vecs = np.vstack(sent_vecs)
tsne = TSNE(n_components=2, random_state=SEED)
emb2d = tsne.fit_transform(sent_vecs)
plt.figure(figsize=(6, 5))
sns.scatterplot(x=emb2d[:, 0], y=emb2d[:, 1], hue=lbls,
                palette="tab10", s=15, legend=False)
plt.title("t-SNE of Sentence Embeddings")
plt.savefig(f"{PLOTS_DIR}/05_tsne.png"); plt.close()

sample_idx = 0
sample_ids = torch.tensor([X_te[sample_idx]], dtype=torch.long).to(device)
tokens = [idx2ch[i] for i in X_te[sample_idx] if i != PAD_IDX]
model(sample_ids)
attn = model.enc.layers[-1].mha.last_attn[0, 0]
attn = attn[:len(tokens), :len(tokens)].numpy()
plt.figure(figsize=(6, 6))
sns.heatmap(attn, xticklabels=tokens, yticklabels=tokens,
            cmap="Reds", cbar=False)
plt.title("Self-Attention Heatmap (Example)")
plt.xticks(rotation=90); plt.yticks(rotation=0)
plt.savefig(f"{PLOTS_DIR}/06_attention_heatmap.png"); plt.close()

print(f"\nAll six plots saved to {PLOTS_DIR}/ directory")
