"""Experiment (unfinished): a target-first autoregressive transformer. The label is the first token, then each column's
value tokens; the score is the log-likelihood ratio of the two labels. Trained on fold 0 only (fold-0 AUC 0.94384),
so it is not in the final stack.

Run: python experiments/train_target_first_lm.py --fold 0
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import ALL_FEATURES, CACHE_DIR, FLOAT_COLS, OOF_DIR, SEED, TARGET
from utils import load_data, load_folds, logits_to_probs, save_oof

PAD_ID = 0
BOS_0 = 1
BOS_1 = 2
COL_OFFSET = 3  # 24 columns -> ids 3..26


def build_tokenized_dataset(force: bool = False) -> dict[str, np.ndarray]:
    """
    Tokenize all 999,944 rows (train + test) into per-column variable-length value token lists
    using a compact vocabulary:
      0 = PAD
      1 = BOS_0 (legit)
      2 = BOS_1 (fraud)
      3..26 = COL_0..COL_23 identifiers
      27.. = Discrete exact tokens (cat/bool/int) + GPT-2 BPE subword tokens for 6 float cols
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "lm_tokens_v1.npz"
    if cache_path.exists() and not force:
        d = np.load(cache_path, allow_pickle=False)
        return {k: d[k] for k in d.files}

    t0 = time.time()
    print("[LM] Tokenizing train + test rows...")
    train, test = load_data()
    n_tr = len(train)
    full = pd.concat([train[ALL_FEATURES], test[ALL_FEATURES]], ignore_index=True)

    root = Path(__file__).resolve().parent.parent
    tr_str = pd.read_csv(root / "playground-series-s6e11" / "train.csv", usecols=FLOAT_COLS, dtype=str)
    te_str = pd.read_csv(root / "playground-series-s6e11" / "test.csv", usecols=FLOAT_COLS, dtype=str)
    full_str = pd.concat([tr_str, te_str], ignore_index=True)

    enc = tiktoken.get_encoding("gpt2")
    next_id = COL_OFFSET + len(ALL_FEATURES)

    # Map each column into fixed-width (N, max_val_len) padded with PAD_ID=0, plus actual val length
    # Discrete cols (18 cols): max_val_len = 1. Float cols (6 cols): max_val_len <= 5.
    col_val_tokens: list[np.ndarray] = []
    col_val_lens: list[np.ndarray] = []

    bpe_vocab: dict[int, int] = {}

    def get_bpe_mapped(tok: int) -> int:
        nonlocal next_id
        if tok not in bpe_vocab:
            bpe_vocab[tok] = next_id
            next_id += 1
        return bpe_vocab[tok]

    for c in ALL_FEATURES:
        if c in FLOAT_COLS:
            s_raw = full_str[c]
            uniques = s_raw.unique()
            tok_map = {}
            max_len = 1
            for s in uniques:
                mapped = [get_bpe_mapped(t) for t in enc.encode(str(s))]
                tok_map[s] = mapped
                if len(mapped) > max_len:
                    max_len = len(mapped)
            arr = np.zeros((len(full), max_len), dtype=np.int32)
            larr = np.zeros(len(full), dtype=np.int8)
            # Map via unique integer index for speed
            codes, uniq_vals = pd.factorize(s_raw, sort=False)
            u_mat = np.zeros((len(uniq_vals), max_len), dtype=np.int32)
            u_len = np.zeros(len(uniq_vals), dtype=np.int8)
            for ui, uv in enumerate(uniq_vals):
                m = tok_map[uv]
                u_mat[ui, : len(m)] = m
                u_len[ui] = len(m)
            arr = u_mat[codes]
            larr = u_len[codes]
            col_val_tokens.append(arr)
            col_val_lens.append(larr)
        else:
            # Discrete / categorical / boolean -> 1 exact value token per column
            vals = full[c].astype(str)
            codes, uniq_vals = pd.factorize(vals, sort=True)
            arr = (codes + next_id).astype(np.int32)[:, None]
            next_id += len(uniq_vals)
            larr = np.ones(len(full), dtype=np.int8)
            col_val_tokens.append(arr)
            col_val_lens.append(larr)

    # Concatenate into padded per-row (N, 24, max_k) tensor for fast random column permutation on GPU/CPU
    max_k = max(a.shape[1] for a in col_val_tokens)
    N = len(full)
    C = len(ALL_FEATURES)
    val_grid = np.zeros((N, C, max_k), dtype=np.int32)
    len_grid = np.zeros((N, C), dtype=np.int8)
    for ci, (a, l) in enumerate(zip(col_val_tokens, col_val_lens, strict=True)):
        val_grid[:, ci, : a.shape[1]] = a
        len_grid[:, ci] = l

    max_seq_len = 1 + C + int(len_grid.sum(axis=1).max())
    out = {
        "val_grid_tr": val_grid[:n_tr],
        "len_grid_tr": len_grid[:n_tr],
        "val_grid_te": val_grid[n_tr:],
        "len_grid_te": len_grid[n_tr:],
        "vocab_size": np.array([next_id], dtype=np.int32),
        "max_seq_len": np.array([max_seq_len], dtype=np.int32),
    }
    np.savez(cache_path, **out)
    print(f"[LM] Cached tokenized dataset in {time.time()-t0:.1f}s | vocab_size={next_id} | max_seq_len={max_seq_len}")
    return out


def pack_sequences_batch(
    val_grid: np.ndarray,
    len_grid: np.ndarray,
    y_vals: np.ndarray,
    perm: np.ndarray,
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pack a batch (B, C, max_k) into padded causal LM sequences:
      [BOS_y, COL_p0, v..., COL_p1, v..., ...]
    Returns:
      tokens: (B, L) long
      loss_mask: (B, L) float (1.0 on value tokens only)
      col_ids: (B, L) long (0..23 for value positions, -1 otherwise)
    """
    B, C, _ = val_grid.shape
    tokens = np.zeros((B, max_seq_len), dtype=np.int64)
    loss_mask = np.zeros((B, max_seq_len), dtype=np.float32)
    col_ids = np.full((B, max_seq_len), -1, dtype=np.int64)

    tokens[:, 0] = np.where(y_vals == 1, BOS_1, BOS_0)
    pos = np.ones(B, dtype=np.int32)
    row_idx = np.arange(B)

    for col_idx in perm:
        tokens[row_idx, pos] = COL_OFFSET + col_idx
        pos += 1
        clens = len_grid[:, col_idx]
        max_cl = int(clens.max())
        for k in range(max_cl):
            active = clens > k
            if not active.any():
                break
            act_rows = row_idx[active]
            act_pos = pos[active]
            tokens[act_rows, act_pos] = val_grid[act_rows, col_idx, k]
            loss_mask[act_rows, act_pos] = 1.0
            col_ids[act_rows, act_pos] = col_idx
            pos[active] += 1

    actual_max = int(pos.max())
    return (
        torch.from_numpy(tokens[:, :actual_max]),
        torch.from_numpy(loss_mask[:, :actual_max]),
        torch.from_numpy(col_ids[:, :actual_max]),
    )


class CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        h, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False, is_causal=True)
        x = x + h
        x = x + self.mlp(self.ln2(x))
        return x


class TargetFirstTransformer(nn.Module):
    def __init__(self, vocab_size: int, max_seq_len: int, d_model: int = 256, n_layers: int = 6, n_head: int = 8, dropout: float = 0.1):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(max_seq_len + 4, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_head, d_model * 3, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.drop(self.tok_emb(x) + self.pos_emb(pos))
        causal = torch.nn.Transformer.generate_square_subsequent_mask(L, device=x.device, dtype=h.dtype)
        for blk in self.blocks:
            h = blk(h, causal)
        h = self.ln_f(h)
        return self.head(h)


@torch.no_grad()
def score_llr(
    model: nn.Module,
    val_grid: np.ndarray,
    len_grid: np.ndarray,
    max_seq_len: int,
    perms: list[np.ndarray],
    device: torch.device,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute exact generative log-likelihood ratio:
      LLR(x) = log P(x | y=1) - log P(x | y=0)
    and per-column LLRs (N, 24) averaged across `perms`.
    """
    model.eval()
    N, C, _ = val_grid.shape
    total_col_llr = np.zeros((N, C), dtype=np.float64)

    for perm in perms:
        perm_col_llr = np.zeros((N, C), dtype=np.float32)
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            B = end - start
            vg = val_grid[start:end]
            lg = len_grid[start:end]

            # Pack once with y=0 and once with y=1
            toks0, mask, cids = pack_sequences_batch(vg, lg, np.zeros(B, dtype=np.int32), perm, max_seq_len)
            toks1 = toks0.clone()
            toks1[:, 0] = BOS_1

            toks0 = toks0.to(device)
            toks1 = toks1.to(device)
            mask_t = mask[:, 1:].to(device)
            targets = toks0[:, 1:]
            cids_t = cids[:, 1:].to(device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "mps" else torch.no_grad():
                logits0 = model(toks0)[:, :-1, :]
                logits1 = model(toks1)[:, :-1, :]

            nll0 = F.cross_entropy(logits0.reshape(-1, logits0.size(-1)).float(), targets.reshape(-1), reduction="none").view(B, -1)
            nll1 = F.cross_entropy(logits1.reshape(-1, logits1.size(-1)).float(), targets.reshape(-1), reduction="none").view(B, -1)
            diff = (nll0 - nll1) * mask_t  # (B, L-1), positive => higher prob under y=1

            # Accumulate per column
            for ci in perm:
                cmask = (cids_t == ci).float()
                perm_col_llr[start:end, ci] = (diff * cmask).sum(dim=1).cpu().numpy()

        total_col_llr += perm_col_llr / len(perms)

    total_llr = total_col_llr.sum(axis=1)
    return total_llr, total_col_llr


def train_one_fold(
    fold: int,
    data: dict,
    y_all: np.ndarray,
    folds: np.ndarray,
    device: torch.device,
    epochs: int = 6,
    batch_size: int = 512,
    lr: float = 1e-3,
    d_model: int = 256,
    n_layers: int = 6,
    n_head: int = 8,
    pos_sample_prob: float = 0.30,
):
    tr_idx = np.where(folds != fold)[0]
    va_idx = np.where(folds == fold)[0]
    vg_tr, lg_tr, y_tr = data["val_grid_tr"][tr_idx], data["len_grid_tr"][tr_idx], y_all[tr_idx]
    vg_va, lg_va, y_va = data["val_grid_tr"][va_idx], data["len_grid_tr"][va_idx], y_all[va_idx]
    vg_te, lg_te = data["val_grid_te"], data["len_grid_te"]

    vocab_size = int(data["vocab_size"][0])
    max_seq_len = int(data["max_seq_len"][0])
    C = len(ALL_FEATURES)

    pos_pool = np.where(y_tr == 1)[0]
    neg_pool = np.where(y_tr == 0)[0]

    rng = np.random.default_rng(SEED + fold * 100)
    torch.manual_seed(SEED + fold)

    model = TargetFirstTransformer(vocab_size, max_seq_len, d_model=d_model, n_layers=n_layers, n_head=n_head, dropout=0.1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02, betas=(0.9, 0.95))
    steps_per_epoch = len(tr_idx) // batch_size
    total_steps = epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)

    # Fixed validation permutations (forward + reverse)
    eval_perms = [np.arange(C), np.arange(C - 1, -1, -1)]
    best_auc = -1.0
    best_state = None
    best_va_llr = None
    best_va_cols = None

    print(f"\n[LM Fold {fold}] vocab={vocab_size}, seq_len={max_seq_len}, steps/epoch={steps_per_epoch}, device={device}", flush=True)
    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        running_loss = 0.0
        n_pos_b = int(round(batch_size * pos_sample_prob))
        n_neg_b = batch_size - n_pos_b

        for step in range(steps_per_epoch):
            idx_p = rng.choice(pos_pool, size=n_pos_b, replace=True)
            idx_n = rng.choice(neg_pool, size=n_neg_b, replace=False)
            b_idx = np.concatenate([idx_p, idx_n])
            rng.shuffle(b_idx)

            perm = rng.permutation(C)
            toks, mask, _ = pack_sequences_batch(vg_tr[b_idx], lg_tr[b_idx], y_tr[b_idx], perm, max_seq_len)
            toks = toks.to(device)
            mask_t = mask[:, 1:].to(device)
            targets = toks[:, 1:]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "mps" else torch.enable_grad():
                logits = model(toks)[:, :-1, :]
                loss_tok = F.cross_entropy(logits.reshape(-1, vocab_size).float(), targets.reshape(-1), reduction="none").view_as(mask_t)
                loss = (loss_tok * mask_t).sum() / mask_t.sum().clamp(min=1.0)

            assert torch.isfinite(loss), f"Non-finite loss at ep {ep} step {step}!"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        va_llr, va_cols = score_llr(model, vg_va, lg_va, max_seq_len, eval_perms, device, batch_size=1024)
        va_auc = roc_auc_score(y_va, va_llr)
        print(
            f"  Ep {ep}/{epochs} | train_loss={running_loss/steps_per_epoch:.4f} | val_AUC={va_auc:.6f} | time={time.time()-ep_t0:.1f}s",
            flush=True,
        )
        if va_auc > best_auc:
            best_auc = va_auc
            best_va_llr = va_llr
            best_va_cols = va_cols
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    # Score test set using 3 permutations for lower variance
    test_perms = [np.arange(C), np.arange(C - 1, -1, -1), np.random.default_rng(SEED + 999).permutation(C)]
    te_llr, te_cols = score_llr(model, vg_te, lg_te, max_seq_len, test_perms, device, batch_size=1024)
    return best_va_llr, best_va_cols, te_llr, te_cols, best_auc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=-1, help="-1 for all 5 folds, or 0..4 for single fold")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train, test = load_data()
    folds = load_folds(5)
    y_all = train[TARGET].astype(np.int32).to_numpy()
    data = build_tokenized_dataset(force=False)

    if args.fold >= 0:
        t0 = time.time()
        va_llr, va_cols, te_llr, te_cols, best_auc = train_one_fold(
            args.fold, data, y_all, folds, device, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, d_model=args.d_model, n_layers=args.n_layers
        )
        print(f"[LM Fold {args.fold}] Best Val AUC = {best_auc:.6f} in {time.time()-t0:.1f}s")
        return

    t0 = time.time()
    C = len(ALL_FEATURES)
    oof_llr = np.zeros(len(train), dtype=np.float64)
    oof_cols = np.zeros((len(train), C), dtype=np.float32)
    test_llr = np.zeros(len(test), dtype=np.float64)
    test_cols = np.zeros((len(test), C), dtype=np.float32)

    for fold in range(5):
        va_idx = np.where(folds == fold)[0]
        va_llr, va_cols, te_llr, te_cols, _ = train_one_fold(
            fold, data, y_all, folds, device, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, d_model=args.d_model, n_layers=args.n_layers
        )
        oof_llr[va_idx] = va_llr
        oof_cols[va_idx] = va_cols
        test_llr += te_llr / 5.0
        test_cols += te_cols / 5.0

    np.save(OOF_DIR / "lm_tf_v1_oof_cols.npy", oof_cols)
    np.save(OOF_DIR / "lm_tf_v1_test_cols.npy", test_cols)

    # Shift LLR by empirical prior log-odds so probs are calibrated
    log_prior = math.log(y_all.mean() / (1.0 - y_all.mean()))
    oof_logit = oof_llr + log_prior
    test_logit = test_llr + log_prior
    save_oof(
        "lm_tf_v1",
        logits_to_probs(oof_logit),
        logits_to_probs(test_logit),
        y_all,
        folds=folds,
        meta={"epochs": args.epochs, "d_model": args.d_model, "n_layers": args.n_layers, "elapsed_sec": time.time() - t0},
        oof_logits=oof_logit,
        test_logits=test_logit,
    )


if __name__ == "__main__":
    main()
