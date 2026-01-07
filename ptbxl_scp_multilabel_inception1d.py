# ptbxl_scp_multilabel_inception1d.py
#
# PTB-XL (records100) - SCP multilabel (scp_codes keys)
# - Misma lógica de loader + etiquetas que tu script CNN baseline
# - Cambia el modelo a Inception1D (PyTorch puro)
# - Reporta métricas en VAL y TEST: AUROC (micro/macro), AUPRC (micro/macro), F1 (micro/macro) con threshold global
#
# Ejecuta:
#   uv run python ptbxl_scp_multilabel_inception1d.py \
#     --root "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1" \
#     --top-k 50 --epochs 1
#
# Test rápido:
#   uv run python ptbxl_scp_multilabel_inception1d.py \
#     --root "..." --top-k 50 --epochs 1 --max-train 200 --max-val 200 --max-test 200
#
# Requiere:
#   pip/uv: wfdb, numpy, pandas, torch, scikit-learn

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

from sklearn.metrics import roc_auc_score, average_precision_score, f1_score


# =========================
# Dataset: WFDB on-the-fly
# =========================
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


# =========================
# Inception1D (PyTorch puro)
# =========================
def conv(in_planes: int, out_planes: int, kernel_size: int = 3, stride: int = 1) -> nn.Conv1d:
    # "same-ish" padding: mantiene T si stride=1 y kernel impar
    return nn.Conv1d(
        in_planes,
        out_planes,
        kernel_size=kernel_size,
        stride=stride,
        padding=(kernel_size - 1) // 2,
        bias=False,
    )


def noop(x):
    return x


class InceptionBlock1d(nn.Module):
    def __init__(self, ni: int, nb_filters: int, kss, stride: int = 1, bottleneck_size: int = 32):
        super().__init__()

        self.bottleneck = conv(ni, bottleneck_size, 1, stride) if bottleneck_size > 0 else noop
        in_b = bottleneck_size if bottleneck_size > 0 else ni

        self.convs = nn.ModuleList([conv(in_b, nb_filters, ks) for ks in kss])
        self.conv_bottle = nn.Sequential(nn.MaxPool1d(3, stride, padding=1), conv(ni, nb_filters, 1))

        out_ch = (len(kss) + 1) * nb_filters
        self.bn_relu = nn.Sequential(nn.BatchNorm1d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x):
        bottled = self.bottleneck(x)
        out = torch.cat([c(bottled) for c in self.convs] + [self.conv_bottle(x)], dim=1)
        return self.bn_relu(out)


class Shortcut1d(nn.Module):
    def __init__(self, ni: int, nf: int):
        super().__init__()
        self.conv = conv(ni, nf, 1)
        self.bn = nn.BatchNorm1d(nf)
        self.act = nn.ReLU(inplace=True)

    def forward(self, inp, out):
        return self.act(out + self.bn(self.conv(inp)))


class InceptionBackbone(nn.Module):
    def __init__(
        self,
        input_channels: int,
        kss,
        depth: int = 6,
        bottleneck_size: int = 32,
        nb_filters: int = 32,
        use_residual: bool = True,
    ):
        super().__init__()
        assert depth % 3 == 0

        self.depth = depth
        self.use_residual = use_residual

        n_ks = len(kss) + 1
        out_ch = n_ks * nb_filters

        self.blocks = nn.ModuleList(
            [
                InceptionBlock1d(
                    input_channels if d == 0 else out_ch,
                    nb_filters=nb_filters,
                    kss=kss,
                    bottleneck_size=bottleneck_size,
                )
                for d in range(depth)
            ]
        )
        self.shortcuts = nn.ModuleList(
            [Shortcut1d(input_channels if d == 0 else out_ch, out_ch) for d in range(depth // 3)]
        )

    def forward(self, x):
        input_res = x
        for d in range(self.depth):
            x = self.blocks[d](x)
            if self.use_residual and d % 3 == 2:
                x = self.shortcuts[d // 3](input_res, x)
                input_res = x.clone()
        return x


class AdaptiveConcatPool1d(nn.Module):
    def __init__(self, sz: int = 1):
        super().__init__()
        self.ap = nn.AdaptiveAvgPool1d(sz)
        self.mp = nn.AdaptiveMaxPool1d(sz)

    def forward(self, x):
        return torch.cat([self.mp(x), self.ap(x)], dim=1)


class Inception1d(nn.Module):
    def __init__(
        self,
        num_labels: int,
        input_channels: int = 12,
        kernel_size: int = 40,
        depth: int = 6,
        bottleneck_size: int = 32,
        nb_filters: int = 32,
        use_residual: bool = True,
        dropout: float = 0.5,
    ):
        super().__init__()

        # multi-escala (hacer impares): 40->39, 20->19, 10->9
        kss = [kernel_size, kernel_size // 2, kernel_size // 4]
        kss = [k - 1 if (k % 2 == 0) else k for k in kss]

        self.backbone = InceptionBackbone(
            input_channels=input_channels,
            kss=kss,
            depth=depth,
            bottleneck_size=bottleneck_size,
            nb_filters=nb_filters,
            use_residual=use_residual,
        )

        n_ks = len(kss) + 1
        ch = n_ks * nb_filters

        self.head = nn.Sequential(
            AdaptiveConcatPool1d(1),  # (B, 2*ch, 1)
            nn.Flatten(),             # (B, 2*ch)
            nn.Linear(2 * ch, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_labels),  # logits
        )

    def forward(self, x):
        x = self.backbone(x)
        return self.head(x)


# =========================
# Métricas multilabel
# =========================
@torch.no_grad()
def eval_loader(model, loader, device, threshold: float):
    model.eval()
    all_logits = []
    all_targets = []

    for xb, yb in loader:
        xb = xb.to(device)
        logits = model(xb).detach().cpu()
        all_logits.append(logits)
        all_targets.append(yb.cpu())

    logits = torch.cat(all_logits, dim=0).numpy()
    y_true = torch.cat(all_targets, dim=0).numpy()

    y_prob = 1.0 / (1.0 + np.exp(-logits))  # sigmoid

    # Micro metrics (flatten)
    y_true_flat = y_true.reshape(-1)
    y_prob_flat = y_prob.reshape(-1)
    y_pred_flat = (y_prob_flat >= threshold).astype(np.int32)

    # AUROC micro puede fallar si todo es 0 o 1 (raro, pero posible en subsets)
    auroc_micro = roc_auc_score(y_true_flat, y_prob_flat) if (y_true_flat.min() != y_true_flat.max()) else np.nan
    auprc_micro = average_precision_score(y_true_flat, y_prob_flat) if (y_true_flat.min() != y_true_flat.max()) else np.nan
    f1_micro = f1_score(y_true_flat, y_pred_flat, zero_division=0)

    # Macro: promedio por clase (omitimos clases degeneradas)
    aurocs = []
    auprcs = []
    f1s = []
    for c in range(y_true.shape[1]):
        yt = y_true[:, c]
        yp = y_prob[:, c]
        yhat = (yp >= threshold).astype(np.int32)

        if yt.min() == yt.max():  # todo 0 o todo 1 -> AUROC/AUPRC no definidos
            continue

        aurocs.append(roc_auc_score(yt, yp))
        auprcs.append(average_precision_score(yt, yp))
        f1s.append(f1_score(yt, yhat, zero_division=0))

    auroc_macro = float(np.mean(aurocs)) if len(aurocs) else np.nan
    auprc_macro = float(np.mean(auprcs)) if len(auprcs) else np.nan
    f1_macro = float(np.mean(f1s)) if len(f1s) else np.nan

    return {
        "auroc_micro": float(auroc_micro) if auroc_micro == auroc_micro else np.nan,
        "auroc_macro": auroc_macro,
        "auprc_micro": float(auprc_micro) if auprc_micro == auprc_micro else np.nan,
        "auprc_macro": auprc_macro,
        "f1_micro": float(f1_micro),
        "f1_macro": f1_macro,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Carpeta PTB-XL (ptbxl_database.csv, scp_statements.csv, records100/...)")
    ap.add_argument("--top-k", type=int, default=50, help="Top-K códigos SCP más frecuentes en TRAIN")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only-known", action="store_true", help="Usar solo códigos presentes en scp_statements.csv")
    ap.add_argument("--threshold", type=float, default=0.5, help="Threshold global para F1")
    ap.add_argument("--use-pos-weight", action="store_true", help="Usa pos_weight por clase en BCEWithLogitsLoss (recomendado con desbalance)")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--max-test", type=int, default=0)
    # hiperparámetros del Inception1D
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--nb-filters", type=int, default=32)
    ap.add_argument("--bottleneck", type=int, default=32)
    ap.add_argument("--kernel-size", type=int, default=40)
    ap.add_argument("--no-residual", action="store_true")
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=5, help="Early stopping: epochs sin mejora antes de parar")
    ap.add_argument("--min-delta", type=float, default=0.0, help="Mejora mínima requerida en val_loss para resetear paciencia")
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device)

    # 1) Cargar metadata
    Y = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    Y["scp_codes"] = Y["scp_codes"].apply(ast.literal_eval)

    # 2) (Opcional) filtrar a códigos “conocidos” por scp_statements
    if args.only_known:
        scp = pd.read_csv(root / "scp_statements.csv", index_col=0)
        known = set(scp.index.tolist())

        def filter_known(d):
            return {k: v for k, v in d.items() if k in known}

        Y["scp_codes"] = Y["scp_codes"].apply(filter_known)

    # 3) Filtrar ECGs sin etiquetas
    Y = Y[Y["scp_codes"].map(len) > 0].copy()

    # 4) Split por folds
    train_df = Y[Y["strat_fold"] <= 8].copy()
    val_df = Y[Y["strat_fold"] == 9].copy()
    test_df = Y[Y["strat_fold"] == 10].copy()

    print("Total con scp_codes no vacíos:", len(Y))
    print("Train/Val/Test:", len(train_df), len(val_df), len(test_df))

    # 5) Top-K por frecuencia en TRAIN
    cnt = Counter()
    for d in train_df["scp_codes"]:
        cnt.update(d.keys())

    available = [c for c, _ in cnt.most_common()]
    k = min(args.top_k, len(available))
    topk_codes = available[:k]
    code2idx = {c: i for i, c in enumerate(topk_codes)}
    print(f"Códigos SCP disponibles en TRAIN: {len(available)}")
    print(f"Usando top-{k} códigos SCP")

    # 6) Filtrar registros sin ninguna etiqueta dentro del top-K
    def has_any_topk(d):
        return any(code in code2idx for code in d.keys())

    train_df = train_df[train_df["scp_codes"].apply(has_any_topk)].copy()
    val_df = val_df[val_df["scp_codes"].apply(has_any_topk)].copy()
    test_df = test_df[test_df["scp_codes"].apply(has_any_topk)].copy()

    if args.max_train and args.max_train > 0:
        train_df = train_df.head(args.max_train).copy()
    if args.max_val and args.max_val > 0:
        val_df = val_df.head(args.max_val).copy()
    if args.max_test and args.max_test > 0:
        test_df = test_df.head(args.max_test).copy()

    train_df = train_df.reset_index()
    val_df = val_df.reset_index()
    test_df = test_df.reset_index()

    print(f"After filtering to top-{k} -> Train/Val/Test:", len(train_df), len(val_df), len(test_df))

    # 7) DataLoaders (macOS: num_workers=0 más estable)
    train_loader = DataLoader(PTBXLSCPDataset(train_df, root, code2idx),
                              batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(PTBXLSCPDataset(val_df, root, code2idx),
                            batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(PTBXLSCPDataset(test_df, root, code2idx),
                             batch_size=args.batch_size, shuffle=False, num_workers=0)

    xb, yb = next(iter(train_loader))
    print("X batch:", tuple(xb.shape), "| Y batch:", tuple(yb.shape))  # (B, 12, 1000), (B, K)

    # 8) Modelo
    model = Inception1d(
        num_labels=k,
        input_channels=xb.shape[1],
        kernel_size=args.kernel_size,
        depth=args.depth,
        bottleneck_size=args.bottleneck,
        nb_filters=args.nb_filters,
        use_residual=not args.no_residual,
        dropout=args.dropout,
    ).to(device)

    # 9) Loss (opcional pos_weight para desbalance)
    if args.use_pos_weight:
        # pos_weight[c] = (neg/pos) en TRAIN
        pos = np.zeros(k, dtype=np.float64)
        for d in train_df["scp_codes"]:
            for code in d.keys():
                j = code2idx.get(code)
                if j is not None:
                    pos[j] += 1.0
        n = float(len(train_df))
        neg = n - pos
        pos = np.clip(pos, 1.0, None)          # evita división por cero
        pos_weight = torch.tensor(neg / pos, dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        print("BCEWithLogitsLoss: usando pos_weight")
    else:
        criterion = nn.BCEWithLogitsLoss()

    optim = torch.optim.Adam(model.parameters(), lr=args.lr)

    # 10) Train + métricas + Early Stopping (val_loss)
    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for epoch in range(1, args.epochs + 1):
        # ---- train ----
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

            train_loss_sum += float(loss.item()) * xb.size(0)
            train_n += xb.size(0)

        train_loss = train_loss_sum / max(train_n, 1)

        # ---- val (loss + métricas) ----
        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        all_logits = []
        all_targets = []

        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)

                val_loss_sum += float(loss.item()) * xb.size(0)
                val_n += xb.size(0)

                all_logits.append(logits.detach().cpu())
                all_targets.append(yb.detach().cpu())

        val_loss = val_loss_sum / max(val_n, 1)

        logits_np = torch.cat(all_logits, dim=0).numpy()
        y_true = torch.cat(all_targets, dim=0).numpy()
        y_prob = 1.0 / (1.0 + np.exp(-logits_np))

        # métricas (mismo estilo que eval_loader)
        y_true_flat = y_true.reshape(-1)
        y_prob_flat = y_prob.reshape(-1)
        y_pred_flat = (y_prob_flat >= args.threshold).astype(np.int32)

        auroc_micro = roc_auc_score(y_true_flat, y_prob_flat) if (y_true_flat.min() != y_true_flat.max()) else np.nan
        auprc_micro = average_precision_score(y_true_flat, y_prob_flat) if (y_true_flat.min() != y_true_flat.max()) else np.nan
        f1_micro = f1_score(y_true_flat, y_pred_flat, zero_division=0)

        aurocs, auprcs, f1s = [], [], []
        for c in range(y_true.shape[1]):
            yt = y_true[:, c]
            yp = y_prob[:, c]
            yhat = (yp >= args.threshold).astype(np.int32)
            if yt.min() == yt.max():
                continue
            aurocs.append(roc_auc_score(yt, yp))
            auprcs.append(average_precision_score(yt, yp))
            f1s.append(f1_score(yt, yhat, zero_division=0))

        auroc_macro = float(np.mean(aurocs)) if len(aurocs) else np.nan
        auprc_macro = float(np.mean(auprcs)) if len(auprcs) else np.nan
        f1_macro = float(np.mean(f1s)) if len(f1s) else np.nan

        print(
            f"epoch {epoch:02d} | train_loss={train_loss:.5f} | val_loss={val_loss:.5f} | "
            f"VAL auroc(micro)={auroc_micro:.4f} auroc(macro)={auroc_macro:.4f} | "
            f"auprc(micro)={auprc_micro:.4f} auprc(macro)={auprc_macro:.4f} | "
            f"f1(micro)={f1_micro:.4f} f1(macro)={f1_macro:.4f} (thr={args.threshold})"
        )

        # ---- early stopping check ----
        improved = (best_val - val_loss) > args.min_delta
        if improved:
            best_val = val_loss
            bad_epochs = 0
            # guarda mejor modelo (en RAM)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping: sin mejora en val_loss por {args.patience} épocas. Mejor val_loss={best_val:.5f}")
                break

    # restaura mejor estado antes de evaluar en TEST
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    # 11) Evaluación final en TEST
    test_metrics = eval_loader(model, test_loader, device, threshold=args.threshold)
    print(
        f"TEST | auroc(micro)={test_metrics['auroc_micro']:.4f} auroc(macro)={test_metrics['auroc_macro']:.4f} | "
        f"auprc(micro)={test_metrics['auprc_micro']:.4f} auprc(macro)={test_metrics['auprc_macro']:.4f} | "
        f"f1(micro)={test_metrics['f1_micro']:.4f} f1(macro)={test_metrics['f1_macro']:.4f} "
        f"(thr={args.threshold})"
    )


if __name__ == "__main__":
    main()