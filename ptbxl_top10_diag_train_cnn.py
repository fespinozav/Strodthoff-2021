# ptbxl_top10_diag_train_cnn.py
#
# Entrena un clasificador multilabel en PTB-XL (records100) usando
# las K clases diagnósticas más frecuentes en TRAIN (diagnostic_superclass).
#
# Ejecuta:
#   uv run python ptbxl_top10_diag_train_cnn.py --root "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3" --epochs 1
#
# Requiere que en --root existan:
#   ptbxl_database.csv, scp_statements.csv, records100/...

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
# Dataset (lee WFDB on-the-fly)
# ---------------------------
class PTBXLDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root: Path, cls2idx: dict):
        self.df = df.reset_index(drop=True)
        self.root = root
        self.cls2idx = cls2idx
        self.num_labels = len(cls2idx)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]

        # records100 => filename_lr
        rec_rel = row["filename_lr"]
        rec_path = (self.root / rec_rel).as_posix()  # sin extensión .hea/.dat

        sig, _ = wfdb.rdsamp(rec_path)                # sig: (T, 12)
        x = torch.from_numpy(sig.astype(np.float32)).transpose(0, 1)  # (12, T)

        y = torch.zeros(self.num_labels, dtype=torch.float32)
        for c in row["diagnostic_superclass"]:
            j = self.cls2idx.get(c)
            if j is not None:
                y[j] = 1.0
        return x, y


# ---------------------------
# Modelo CNN 1D simple (baseline)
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

            nn.AdaptiveAvgPool1d(1),   # (B, 128, 1)
            nn.Flatten(),              # (B, 128)
            nn.Linear(128, num_labels) # logits (sin sigmoid)
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------
# MAIN
# ---------------------------
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="Carpeta PTB-XL (contiene ptbxl_database.csv, scp_statements.csv, records100/...)")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--max-train", type=int, default=0, help="Opcional: limita TRAIN a N muestras (0 = sin límite)")
ap.add_argument("--max-val", type=int, default=0, help="Opcional: limita VAL a N muestras (0 = sin límite)")
ap.add_argument("--top-k", type=int, default=10, help="Cantidad de clases más frecuentes a usar (si hay menos disponibles, se usan todas)")
args = ap.parse_args()

root = Path(args.root).expanduser().resolve()
torch.manual_seed(args.seed)
np.random.seed(args.seed)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("device:", device)

# 1) Cargar metadata y parsear scp_codes
Y = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
Y["scp_codes"] = Y["scp_codes"].apply(ast.literal_eval)

# 2) Cargar scp_statements y filtrar diagnósticos
agg = pd.read_csv(root / "scp_statements.csv", index_col=0)
agg = agg[agg["diagnostic"] == 1]
code_to_diagclass = agg["diagnostic_class"].to_dict()

# 3) Construir diagnostic_superclass (lista por ECG)
diag_lists = []
for d in Y["scp_codes"].values:
    classes = set()
    for code in d.keys():
        if code in code_to_diagclass:
            classes.add(code_to_diagclass[code])
    diag_lists.append(sorted(classes))
Y["diagnostic_superclass"] = diag_lists

# filtrar ECGs sin etiquetas diagnósticas
Y = Y[Y["diagnostic_superclass"].map(len) > 0].copy()

# 4) Split por strat_fold (simple y reproducible)
# test_fold=10 (no lo usamos aquí), val_fold=9, train <=8
train_df = Y[Y["strat_fold"] <= 8].copy()
val_df   = Y[Y["strat_fold"] == 9].copy()

print("Total diagnostic:", len(Y))
print("Train/Val:", len(train_df), len(val_df))

# 5) Top-K clases más frecuentes en TRAIN
cnt = Counter()
for lst in train_df["diagnostic_superclass"]:
    cnt.update(lst)

available_classes = [c for c, _ in cnt.most_common()]  # en orden de frecuencia
k = min(args.top_k, len(available_classes))
top_k_classes = available_classes[:k]

print(f"Clases disponibles (diagnostic_superclass): {len(available_classes)}")
print(f"Usando top-{k} clases:", top_k_classes)

cls2idx = {c: i for i, c in enumerate(top_k_classes)}
num_labels = len(top_k_classes)

# 6) Filtrar train/val a registros que tengan AL MENOS una de las top-k
def keep_any_topk(lst):
    return any(c in cls2idx for c in lst)

train_df = train_df[train_df["diagnostic_superclass"].apply(keep_any_topk)].copy()
val_df   = val_df[val_df["diagnostic_superclass"].apply(keep_any_topk)].copy()

# opcional: limitar tamaños para pruebas rápidas
if args.max_train and args.max_train > 0:
    train_df = train_df.head(args.max_train).copy()
if args.max_val and args.max_val > 0:
    val_df = val_df.head(args.max_val).copy()

train_df = train_df.reset_index()
val_df = val_df.reset_index()

print(f"After filtering to top-{k} -> Train/Val:", len(train_df), len(val_df))

# 7) DataLoaders (macOS: num_workers=0 suele ser lo más estable)
train_loader = DataLoader(PTBXLDataset(train_df, root, cls2idx),
                          batch_size=args.batch_size, shuffle=True, num_workers=0)
val_loader   = DataLoader(PTBXLDataset(val_df, root, cls2idx),
                          batch_size=args.batch_size, shuffle=False, num_workers=0)

# sanity check shapes
xb, yb = next(iter(train_loader))
print("X batch:", tuple(xb.shape), "| Y batch:", tuple(yb.shape))  # (B, 12, T), (B, K)

# 8) Modelo + loss + optim
model = SimpleECGCNN(num_labels=num_labels, in_ch=xb.shape[1]).to(device)
criterion = nn.BCEWithLogitsLoss()
optim = torch.optim.Adam(model.parameters(), lr=args.lr)

# 9) Train loop mínimo
for epoch in range(1, args.epochs + 1):
    model.train()
    train_loss_sum = 0.0
    train_n = 0

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optim.zero_grad()
        logits = model(xb)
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


# uv run python ptbxl_top10_diag_train_cnn.py --root "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1" --epochs 1 --top-k 10