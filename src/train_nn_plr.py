"""PyTorch MLP with periodic (PLR) numerical embeddings (nn_plr_v1, OOF AUC 0.94972). Uses Apple MPS when available.

Run: python src/train_nn_plr.py
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from config import CAT_COLS, SEED, TARGET
from features import build_static_features
from lean_ablate import assemble_lean
from utils import load_data, load_folds, logits_to_probs, save_oof


class PeriodicEmbedding(nn.Module):
    """PLR-style periodic sinusoidal + linear numerical embedding."""
    def __init__(self, n_num: int, n_bins: int = 16, sigma: float = 0.1):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_num, n_bins) * sigma)
        self.proj = nn.Parameter(torch.randn(n_num, 2 * n_bins, 8) * 0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_num)
        v = 2.0 * np.pi * x.unsqueeze(-1) * self.weight.unsqueeze(0)  # (B, n_num, n_bins)
        sc = torch.cat([torch.sin(v), torch.cos(v)], dim=-1)  # (B, n_num, 2*n_bins)
        emb = torch.einsum("bnk,nkd->bnd", sc, self.proj)
        return F.silu(emb).flatten(1)  # (B, n_num * 8)


class PLRResNet(nn.Module):
    def __init__(self, n_num: int, cat_cards: list[int], d_hidden: int = 256, n_blocks: int = 3, dropout: float = 0.2):
        super().__init__()
        self.plr = PeriodicEmbedding(n_num, n_bins=12, sigma=0.15)
        self.cat_embs = nn.ModuleList([nn.Embedding(c + 1, 8) for c in cat_cards])
        in_dim = n_num * 8 + n_num + len(cat_cards) * 8

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_hidden),
                nn.Linear(d_hidden, d_hidden),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(d_hidden, d_hidden),
                nn.Dropout(dropout),
            )
            for _ in range(n_blocks)
        ])
        self.head = nn.Sequential(nn.LayerNorm(d_hidden), nn.Linear(d_hidden, 1))

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        cat_out = [emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embs)]
        h = torch.cat([x_num, self.plr(x_num)] + cat_out, dim=1)
        h = self.in_proj(h)
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h).squeeze(-1)


def train_fold(fold: int, bundle, y_all: np.ndarray, folds: np.ndarray, device: torch.device, epochs: int = 15, batch_size: int = 1024):
    tr_idx = np.where(folds != fold)[0]
    va_idx = np.where(folds == fold)[0]
    X_tr, X_va, X_te = assemble_lean(bundle, tr_idx, va_idx, y_all, include_bpe=True, smooth=20.0, te_seed=SEED + fold)

    num_cols = [c for c in X_tr.columns if c not in CAT_COLS]
    sc = StandardScaler().fit(X_tr[num_cols].to_numpy(dtype=np.float64))
    xn_tr = sc.transform(X_tr[num_cols].to_numpy(dtype=np.float64)).astype(np.float32)
    xn_va = sc.transform(X_va[num_cols].to_numpy(dtype=np.float64)).astype(np.float32)
    xn_te = sc.transform(X_te[num_cols].to_numpy(dtype=np.float64)).astype(np.float32)

    xc_tr_list, xc_va_list, xc_te_list, cards = [], [], [], []
    for c in CAT_COLS:
        uniq = {v: i for i, v in enumerate(X_tr[c].astype(str).unique())}
        cards.append(len(uniq))
        xc_tr_list.append(X_tr[c].astype(str).map(uniq).fillna(len(uniq)).to_numpy(dtype=np.int64))
        xc_va_list.append(X_va[c].astype(str).map(uniq).fillna(len(uniq)).to_numpy(dtype=np.int64))
        xc_te_list.append(X_te[c].astype(str).map(uniq).fillna(len(uniq)).to_numpy(dtype=np.int64))
    xc_tr = np.stack(xc_tr_list, axis=1)
    xc_va = np.stack(xc_va_list, axis=1)
    xc_te = np.stack(xc_te_list, axis=1)

    y_tr = y_all[tr_idx].astype(np.float32)
    y_va = y_all[va_idx]

    torch.manual_seed(SEED + fold)
    rng = np.random.default_rng(SEED + fold)
    model = PLRResNet(len(num_cols), cards, d_hidden=256, n_blocks=3, dropout=0.2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    steps_per_ep = (len(tr_idx) + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=1e-5)

    xn_tr_t = torch.from_numpy(xn_tr)
    xc_tr_t = torch.from_numpy(xc_tr)
    y_tr_t = torch.from_numpy(y_tr)

    @torch.no_grad()
    def predict_logits(xn_np, xc_np):
        model.eval()
        out = []
        for s in range(0, len(xn_np), 4096):
            e = min(s + 4096, len(xn_np))
            out.append(model(torch.from_numpy(xn_np[s:e]).to(device), torch.from_numpy(xc_np[s:e]).to(device)).cpu().numpy())
        return np.concatenate(out)

    top_checkpoints = []
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(tr_idx))
        loss_sum = 0.0
        for s in range(0, len(tr_idx), batch_size):
            idx = perm[s : s + batch_size]
            xb_n = xn_tr_t[idx].to(device)
            xb_c = xc_tr_t[idx].to(device)
            yb = y_tr_t[idx].to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb_n, xb_c)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            assert torch.isfinite(loss), f"Non-finite loss at ep {ep}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())

        va_z = predict_logits(xn_va, xc_va)
        va_auc = roc_auc_score(y_va, va_z)
        top_checkpoints.append((va_auc, va_z, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}))
        top_checkpoints.sort(key=lambda t: t[0], reverse=True)
        top_checkpoints = top_checkpoints[:3]

    # Average top-3 checkpoints
    va_z_avg = np.mean([t[1] for t in top_checkpoints], axis=0)
    te_z_avg = np.zeros(len(xn_te), dtype=np.float64)
    for _, _, state in top_checkpoints:
        model.load_state_dict({k: v.to(device) for k, v in state.items()})
        te_z_avg += predict_logits(xn_te, xc_te) / len(top_checkpoints)

    auc_avg = roc_auc_score(y_va, va_z_avg)
    print(f"  [nn_plr Fold {fold}] top3-avg AUC={auc_avg:.6f} (best_single={top_checkpoints[0][0]:.6f})", flush=True)
    return va_z_avg, te_z_avg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train, test = load_data()
    folds = load_folds(5)
    y_all = train[TARGET].astype(np.int32).to_numpy()
    bundle = build_static_features(train, test, force=False)

    oof_z = np.zeros(len(train), dtype=np.float64)
    test_z = np.zeros(len(test), dtype=np.float64)
    for fold in range(5):
        va_idx = np.where(folds == fold)[0]
        va_z, te_z = train_fold(fold, bundle, y_all, folds, device, epochs=args.epochs)
        oof_z[va_idx] = va_z
        test_z += te_z / 5.0

    save_oof(
        "nn_plr_v1",
        logits_to_probs(oof_z),
        logits_to_probs(test_z),
        y_all,
        folds=folds,
        meta={"epochs": args.epochs, "device": str(device), "elapsed_sec": time.time() - t0},
        oof_logits=oof_z,
        test_logits=test_z,
    )


if __name__ == "__main__":
    main()
