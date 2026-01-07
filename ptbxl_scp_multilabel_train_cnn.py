## uv run python ptbxl_scp_multilabel_train_cnn.py \
#  --root "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1" \
#  --top-k 50 \
#  --epochs 1

# ptbxl_scp_multilabel_train_cnn.py
#
# PTB-XL (records100) - SCP multilabel (códigos finos de scp_codes)
# - Construye etiquetas multilabel desde scp_codes (keys del dict)
# - Selecciona Top-K códigos más frecuentes en TRAIN (folds 1..8)
# - Entrena un CNN 1D simple 1+ épocas con BCEWithLogitsLoss
#
# Ejecuta:
#   uv run python ptbxl_scp_multilabel_train_cnn.py --root "ptb-xl-...-1.0.1" --top-k 50 --epochs 1

from pathlib import Path
import argparse
import ast
from collections import Counter

import numpy as np
import pandas as pd
import wfdb

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ---------------------------
# Dataset: lee WFDB on-the-fly
# ---------------------------
class PTBXLSCPDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root: Path, code2idx: dict):
        self.df = df.reset_index(drop=True)
        self.root = root
        self.code2idx = code2idx
        self.num_labels = len(code2idx)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]

        # records100 -> filename_lr (sin extensión .hea/.dat)
        rec_rel = row["filename_lr"]
        rec_path = (self.root / rec_rel).as_posix()

        sig, _ = wfdb.rdsamp(rec_path)  # (T, 12)
        x = torch.from_numpy(sig.astype(np.float32)).transpose(0, 1)  # (12, T)

        y = torch.zeros(self.num_labels, dtype=torch.float32)
        for code in row["scp_codes"].keys():
            j = self.code2idx.get(code)
            if j is not None:
                y[j] = 1.0

        return x, y


# ---------------------------
# Modelo baseline: CNN 1D simple
# ---------------------------
class SimpleECGCNN(nn.Module):
    def __init__(self, num_labels: int, in_ch: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool1d(1),  # (B, 128, 1)
            nn.Flatten(),             # (B, 128)
            nn.Linear(128, num_labels) # logits
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------
# MAIN
# ---------------------------
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="Carpeta PTB-XL (contiene ptbxl_database.csv, scp_statements.csv, records100/...)")
ap.add_argument("--top-k", type=int, default=50, help="Top-K códigos SCP más frecuentes en TRAIN")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--only-known", action="store_true", help="Filtra scp_codes para usar solo códigos que existan en scp_statements.csv")
ap.add_argument("--max-train", type=int, default=0, help="Opcional: limita TRAIN a N muestras (0 = sin límite)")
ap.add_argument("--max-val", type=int, default=0, help="Opcional: limita VAL a N muestras (0 = sin límite)")
args = ap.parse_args()

root = Path(args.root).expanduser().resolve()

torch.manual_seed(args.seed)
np.random.seed(args.seed)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("device:", device)

# 1) Cargar metadata
Y = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
Y["scp_codes"] = Y["scp_codes"].apply(ast.literal_eval)

# 2) (Opcional) filtrar scp_codes a “códigos conocidos” según scp_statements
known_codes = None
if args.only_known:
    scp = pd.read_csv(root / "scp_statements.csv", index_col=0)
    known_codes = set(scp.index.tolist())

    def filter_known(d):
        return {k: v for k, v in d.items() if k in known_codes}

    Y["scp_codes"] = Y["scp_codes"].apply(filter_known)

# 3) Filtrar ECGs sin scp_codes (vacíos)
Y = Y[Y["scp_codes"].map(len) > 0].copy()

# 4) Split por folds (reproducible)
train_df = Y[Y["strat_fold"] <= 8].copy()
val_df   = Y[Y["strat_fold"] == 9].copy()
test_df  = Y[Y["strat_fold"] == 10].copy()  # no lo usamos aún, pero queda listo

print("Total con scp_codes no vacíos:", len(Y))
print("Train/Val/Test:", len(train_df), len(val_df), len(test_df))

# 5) Elegir top-K códigos SCP por frecuencia en TRAIN
cnt = Counter()
for d in train_df["scp_codes"]:
    cnt.update(d.keys())

available = [c for c, _ in cnt.most_common()]
k = min(args.top_k, len(available))
topk_codes = available[:k]
code2idx = {c: i for i, c in enumerate(topk_codes)}
print(f"Códigos SCP disponibles en TRAIN: {len(available)}")
print(f"Usando top-{k} códigos SCP")

# 6) Filtrar registros que no tengan ninguna etiqueta dentro del top-K
def has_any_topk(d):
    return any(code in code2idx for code in d.keys())

train_df = train_df[train_df["scp_codes"].apply(has_any_topk)].copy()
val_df   = val_df[val_df["scp_codes"].apply(has_any_topk)].copy()

if args.max_train and args.max_train > 0:
    train_df = train_df.head(args.max_train).copy()
if args.max_val and args.max_val > 0:
    val_df = val_df.head(args.max_val).copy()

train_df = train_df.reset_index()
val_df   = val_df.reset_index()

print(f"After filtering to top-{k} -> Train/Val:", len(train_df), len(val_df))

# 7) DataLoaders (macOS: num_workers=0 suele ser lo más estable)
train_loader = DataLoader(
    PTBXLSCPDataset(train_df, root, code2idx),
    batch_size=args.batch_size, shuffle=True, num_workers=0
)
val_loader = DataLoader(
    PTBXLSCPDataset(val_df, root, code2idx),
    batch_size=args.batch_size, shuffle=False, num_workers=0
)

xb, yb = next(iter(train_loader))
print("X batch:", tuple(xb.shape), "| Y batch:", tuple(yb.shape))  # (B, 12, 1000), (B, K)

# 8) Modelo + loss + optim
model = SimpleECGCNN(num_labels=k, in_ch=xb.shape[1]).to(device)
criterion = nn.BCEWithLogitsLoss()
optim = torch.optim.Adam(model.parameters(), lr=args.lr)

# 9) Entrenamiento mínimo
for epoch in range(1, args.epochs + 1):
    model.train()
    train_loss_sum = 0.0
    train_n = 0

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        optim.zero_grad()
        logits = model(xb)          # logits (sin sigmoid)
        loss = criterion(logits, yb)
        loss.backward()
        optim.step()

        train_loss_sum += loss.item() * xb.size(0)
        train_n += xb.size(0)

    train_loss = train_loss_sum / max(train_n, 1)

    model.eval()
    val_loss_sum = 0.0
    val_n = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = criterion(model(xb), yb)
            val_loss_sum += loss.item() * xb.size(0)
            val_n += xb.size(0)

    val_loss = val_loss_sum / max(val_n, 1)
    print(f"epoch {epoch:02d} | train_loss={train_loss:.5f} | val_loss={val_loss:.5f}")

