


import os, math, random, numpy as np, pandas as pd, torch, matplotlib
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix,
                             roc_curve, precision_recall_curve, auc)
from sklearn.manifold import TSNE
from tqdm.auto import tqdm
import matplotlib.pyplot as plt; import seaborn as sns; sns.set(style="whitegrid")
# ---------- Required to display Chinese text in plots ---------- #
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False
# --------------------------------------------------------------- #

# ------------------- Hyperparameters ------------------- #
SEED, BATCH, EPOCHS = 42, 32, 200
MAXLEN, DMODEL, NHEAD = 128, 256, 4
FFDIM, NLAYER, DROP   = 256, 4, 0.1
LR, ALPHA_INTEN       = 1e-3, 0.8
DATA_PATH = "./data.csv"
ENCODING  = "gbk"
PLOTS_DIR = "./plots"; os.makedirs(PLOTS_DIR, exist_ok=True)
ABL_EPOCHS = 3          # Epochs per ablation experiment
# ------------------------------------------------------- #

# Set random seed and device
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ========= 1. Load data ========= #
df = pd.read_csv(DATA_PATH, encoding=ENCODING,
                 names=["label", "text"], skiprows=1)
df["label"] = df["label"].astype(int)
texts, labels = df["text"].tolist(), df["label"].tolist()

# ------------ Build vocabulary and linguistic embedding index ------------ #
special = ["[PAD]", "[UNK]"]
vocab = set(ch for t in texts for ch in t)
idx2ch = special + sorted(vocab); ch2idx = {c:i for i,c in enumerate(idx2ch)}
PAD, VOC = 0, len(idx2ch)

# Define language type
def lang_type(ch):
    if ch == "[PAD]": return 0
    if '\u4e00' <= ch <= '\u9fff': return 1  # Chinese
    if ch.isalpha():               return 2  # Alphabet
    if ch.isdigit():               return 3  # Digit
    return 4                       # Other
LANG_C = 5
INT_SET = set("很超极贼太巨爆爽!！?")  # Intensity indicators
INT_C = 2  # 0 = no intensity, 1 = intensity

# Encode text into tokens, language types, and intensity features
def encode(s):
    tok, lg, inten = [], [], []
    for ch in s[:MAXLEN]:
        tok.append(ch2idx.get(ch, 1))
        lg.append(lang_type(ch))
        inten.append(1 if ch in INT_SET else 0)
    pad = MAXLEN - len(tok)
    return (tok+[PAD]*pad, lg+[0]*pad, inten+[0]*pad)

data_enc = [encode(t) for t in texts]
inten_labels = [l % 3 for l in labels]           # 0 = neutral, 1 = medium, 2 = strong
lang_labels  = [0 if l < 6 else 1 for l in labels]  # 0 = Chinese, 1 = English

# ------------ 2. Split data ------------ #
X_tr, X_te, y_tr, y_te, I_tr, I_te, L_tr, L_te = train_test_split(
    data_enc, labels, inten_labels, lang_labels,
    test_size=0.2, stratify=labels, random_state=SEED)

# PyTorch Dataset class
class DS(torch.utils.data.Dataset):
    def __init__(self, enc, y, inten, lang):
        self.tok = torch.tensor([e[0] for e in enc])
        self.lg  = torch.tensor([e[1] for e in enc])
        self.int = torch.tensor([e[2] for e in enc])
        self.y, self.yI, self.yL = map(torch.tensor, (y, inten, lang))
    def __len__(self): return len(self.y)
    def __getitem__(self,i):
        return self.tok[i], self.lg[i], self.int[i], self.y[i], self.yI[i], self.yL[i]

# DataLoader for training and testing
train_loader = torch.utils.data.DataLoader(DS(X_tr,y_tr,I_tr,L_tr), batch_size=BATCH, shuffle=True)
test_loader  = torch.utils.data.DataLoader(DS(X_te,y_te,I_te,L_te), batch_size=BATCH)

# ========= 3. Model components ========= #
# (unchanged)

# ========= 4. Multi-task Transformer ========= #
# (unchanged)

# ========= 5. Loss function ========= #
# Compute class weights for focal loss
class_counts = np.bincount(labels, minlength=12)
inv = class_counts.max() / np.clip(class_counts, 1, None)
base = np.array([1 + ALPHA_INTEN * (c % 3) for c in range(12)])
FOCAL_W = torch.tensor(inv * base, dtype=torch.float32).to(device)

# Multi-task loss combination
def criterion(outputs, y, yI, yL, model):
    main, auxI, auxL, _ = outputs
    loss_main = torch.nn.CrossEntropyLoss(weight=FOCAL_W if model.focal else None)(main, y)
    if model.mtl:
        lossI = torch.nn.CrossEntropyLoss()(auxI, yI)
        lossL = torch.nn.CrossEntropyLoss()(auxL, yL)
        return loss_main + 0.3 * lossI + 0.3 * lossL
    else:
        return loss_main

# ========= 6. Training and Evaluation ========= #
# Train model and log performance
def train_model(model, epochs):
    optim = torch.optim.Adam(model.parameters(), lr=LR)
    train_loss, val_f1, val_accI, val_accL = [], [], [], []
    for ep in range(1, epochs + 1):
        model.train(); ep_loss = 0
        for tok, lg, inten, y, yI, yL in train_loader:
            tok, lg, inten, y, yI, yL = (tok.to(device), lg.to(device), inten.to(device),
                                        y.to(device), yI.to(device), yL.to(device))
            optim.zero_grad()
            loss = criterion(model(tok, lg, inten), y, yI, yL, model)
            loss.backward(); optim.step(); ep_loss += loss.item()
        train_loss.append(ep_loss / len(train_loader))

        # Evaluate on validation
        acc, p, r, f, _ = eval_main(model)
        val_f1.append(f)

        if model.mtl:
            accI = eval_aux(model, task="inten")
            accL = eval_aux(model, task="lang")
        else:
            accI = accL = 0
        val_accI.append(accI); val_accL.append(accL)
        print(f"[Epoch {ep}] F1={f:.4f}  IntAcc={accI:.3f}  LangAcc={accL:.3f}")
    return train_loss, val_f1, val_accI, val_accL

# Evaluate main task
def eval_main(model):
    model.eval(); preds, golds = [], []
    with torch.no_grad():
        for tok, lg, inten, y, _, _ in test_loader:
            out, _, _, _ = model(tok.to(device), lg.to(device), inten.to(device))
            preds.extend(out.argmax(1).cpu().numpy()); golds.extend(y.numpy())
    acc = accuracy_score(golds, preds)
    p, r, f, _ = precision_recall_fscore_support(golds, preds, average="weighted", zero_division=0)
    return acc, p, r, f, preds

# Evaluate auxiliary tasks
def eval_aux(model, task="inten"):
    model.eval(); preds, golds = [], []
    idx = 4 if task == "inten" else 5
    with torch.no_grad():
        for items in test_loader:
            tok, lg, inten = items[0].to(device), items[1].to(device), items[2].to(device)
            aux_target = items[idx].numpy()
            out = model(tok, lg, inten)[1 if task == "inten" else 2]
            preds.extend(out.argmax(1).cpu().numpy()); golds.extend(aux_target)
    return accuracy_score(golds, preds)

# ========= 7. Train main model ========= #
print("\n=== Training main model ===")
model_main = MTLTransformer().to(device)
tr_loss, vf1, vaccI, vaccL = train_model(model_main, EPOCHS)
acc, p, r, f, y_pred = eval_main(model_main)[:5]

print("\nFinal Metrics:")
print(f"Accuracy : {acc:.4f}\nPrecision: {p:.4f}\nRecall   : {r:.4f}\nF1-score : {f:.4f}")
print("\nClassification Report:\n", classification_report(eval_main(model_main)[4], y_pred, digits=4))

# ========= 8. Ablation experiments ========= #
print("\n=== Ablation Experiments (3 epochs each) ===")
abl_configs = {
    "NoLangEmb": dict(use_lang=False),
    "NoIntEmb": dict(use_inten=False),
    "NoMTL_Focal": dict(mtl=False, focal=False)
}
abl_results = {}
for name, cfg in abl_configs.items():
    print(f"\n-- Training {name}")
    model_ab = MTLTransformer(**cfg).to(device)
    _ = train_model(model_ab, ABL_EPOCHS)
    _, _, _, F, _ = eval_main(model_ab)
    abl_results[name] = F

# ========= 9. Plotting (12 charts) ========= #
# The rest of the plotting section already uses English — no change needed here

# Final message
print(f"\n12 plots saved to {PLOTS_DIR}/")
