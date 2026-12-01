"""Sparse joint logistic regression: log/spline numerics + one-hot exact values, digit keys and BPE tokens + nested TE
(glm_sparse_v1, OOF AUC 0.95015). Also saves inner-fold logits used as a leak-free offset by the GLM-offset GBDTs.

Run: python src/train_glm.py
"""
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from config import ALL_FEATURES, BOOL_COLS, CACHE_DIR, CAT_COLS, NUM_COLS, OOF_DIR, SEED, TARGET
from features import build_static_features, compute_nested_te_block
from utils import load_data, load_folds, logits_to_probs, save_oof


def build_static_sparse_blocks(train: pd.DataFrame, test: pd.DataFrame, bundle: dict) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Build clean lean static sparse feature block (zero target info, zero C/D bloat)."""
    cache_path = CACHE_DIR / "glm_static_sparse_lean_v1.npz"
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        X_full = sparse.csr_matrix((data["data"], data["indices"], data["indptr"]), shape=tuple(data["shape"]))
        n_tr = len(train)
        return X_full[:n_tr], X_full[n_tr:]

    t0 = time.time()
    print("[glm] Building lean static sparse design matrix...")
    n_tr = len(train)
    full = pd.concat([train[ALL_FEATURES], test[ALL_FEATURES]], ignore_index=True)

    # 1. Log-scaled dense numerics + Spline basis
    z_df = full[NUM_COLS].astype(np.float64).copy()
    for c in ("amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km"):
        z_df[c] = np.log1p(z_df[c].clip(lower=0.0))
    z_scaled = StandardScaler().fit_transform(z_df.to_numpy())
    spl = SplineTransformer(n_knots=8, degree=3, knots="quantile").fit_transform(z_scaled)

    boo_mat = sparse.csr_matrix(full[BOOL_COLS].astype(np.float32).to_numpy())
    cat_ohe = OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit_transform(full[CAT_COLS].astype(str))

    # 2. Exact values + truncated digit keys + BPE token keys one-hot (min_frequency=5)
    b_keys = pd.concat([bundle["b_keys_tr"], bundle["b_keys_te"]], ignore_index=True)
    exact_df = pd.concat([full[NUM_COLS].astype(np.float64), b_keys], axis=1)
    exact_ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=5, dtype=np.float32).fit_transform(exact_df)

    X_full = sparse.hstack(
        [
            sparse.csr_matrix(z_scaled.astype(np.float32)),
            sparse.csr_matrix(spl.astype(np.float32)),
            boo_mat,
            cat_ohe,
            exact_ohe,
        ]
    ).tocsr()
    np.savez(
        cache_path,
        data=X_full.data,
        indices=X_full.indices,
        indptr=X_full.indptr,
        shape=np.array(X_full.shape),
    )
    print(f"[glm] Built lean static sparse matrix {X_full.shape} in {time.time()-t0:.1f}s")
    return X_full[:n_tr], X_full[n_tr:]


def build_fold_te_matrix(bundle: dict, tr_idx: np.ndarray, va_idx: np.ndarray, y_all: np.ndarray, seed: int = SEED):
    """Compute standardized nested OOF Log-Odds TE matrix strictly inside tr_idx (raw + digits + BPE)."""
    y_tr = y_all[tr_idx]
    ka_tr = bundle["a_keys_tr"][ALL_FEATURES].iloc[tr_idx].reset_index(drop=True)
    ka_va = bundle["a_keys_tr"][ALL_FEATURES].iloc[va_idx].reset_index(drop=True)
    ka_te = bundle["a_keys_te"][ALL_FEATURES].reset_index(drop=True)

    kb_tr = bundle["b_keys_tr"].iloc[tr_idx].reset_index(drop=True)
    kb_va = bundle["b_keys_tr"].iloc[va_idx].reset_index(drop=True)
    kb_te = bundle["b_keys_te"].reset_index(drop=True)

    keys_tr = pd.concat([ka_tr, kb_tr], axis=1)
    keys_va = pd.concat([ka_va, kb_va], axis=1)
    keys_te = pd.concat([ka_te, kb_te], axis=1)

    te_tr, te_va, te_te = compute_nested_te_block(keys_tr, y_tr, keys_va, keys_te, smooths=(20.0,), seed=seed, prefix="te")

    M_tr = te_tr.to_numpy(dtype=np.float64)
    M_va = te_va.to_numpy(dtype=np.float64)
    M_te = te_te.to_numpy(dtype=np.float64)

    sc = StandardScaler().fit(M_tr)
    return (
        sparse.csr_matrix(sc.transform(M_tr).astype(np.float32)),
        sparse.csr_matrix(sc.transform(M_va).astype(np.float32)),
        sparse.csr_matrix(sc.transform(M_te).astype(np.float32)),
    )


def main():
    t0 = time.time()
    train, test = load_data()
    folds = load_folds(5)
    y_all = train[TARGET].astype(np.int32).to_numpy()
    bundle = build_static_features(train, test, force=False)
    X_s_tr, X_s_te = build_static_sparse_blocks(train, test, bundle)

    # Step A: Tune C on Fold 0
    tr0 = np.where(folds != 0)[0]
    va0 = np.where(folds == 0)[0]
    te0_tr, te0_va, _ = build_fold_te_matrix(bundle, tr0, va0, y_all, seed=SEED)
    D0_tr = sparse.hstack([X_s_tr[tr0], te0_tr]).tocsr()
    D0_va = sparse.hstack([X_s_tr[va0], te0_va]).tocsr()

    best_c, best_auc0 = 0.01, -1.0
    for C in [0.003, 0.01, 0.03, 0.1]:
        m = LogisticRegression(C=C, max_iter=2000, tol=1e-5)
        m.fit(D0_tr, y_all[tr0])
        z0 = m.decision_function(D0_va)
        auc0 = roc_auc_score(y_all[va0], z0)
        print(f"  [GLM tune Fold 0] C={C:5.3f} -> AUC={auc0:.6f} (iters={m.n_iter_[0]})", flush=True)
        if auc0 > best_auc0:
            best_auc0 = auc0
            best_c = C
    print(f"[glm] Selected C={best_c} (Fold 0 AUC={best_auc0:.6f})", flush=True)

    # Step B: Full 5-fold CV + inner-OOF train logits for leak-free GBDT base_margin
    oof_logit = np.zeros(len(train), dtype=np.float64)
    test_logit = np.zeros(len(test), dtype=np.float64)
    inner_tr_logits = {}

    for fold in range(5):
        f_t0 = time.time()
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        te_tr, te_va, te_te = build_fold_te_matrix(bundle, tr_idx, va_idx, y_all, seed=SEED + fold * 10)
        D_tr = sparse.hstack([X_s_tr[tr_idx], te_tr]).tocsr()
        D_va = sparse.hstack([X_s_tr[va_idx], te_va]).tocsr()
        D_te = sparse.hstack([X_s_te, te_te]).tocsr()

        m = LogisticRegression(C=best_c, max_iter=3000, tol=1e-6)
        m.fit(D_tr, y_all[tr_idx])
        oof_logit[va_idx] = m.decision_function(D_va)
        test_logit += m.decision_function(D_te) / 5.0

        skf_in = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED + fold)
        z_tr_in = np.zeros(len(tr_idx), dtype=np.float32)
        for itr, iva in skf_in.split(np.zeros(len(tr_idx)), y_all[tr_idx]):
            m_in = LogisticRegression(C=best_c, max_iter=2000, tol=1e-5)
            m_in.fit(D_tr[itr], y_all[tr_idx][itr])
            z_tr_in[iva] = m_in.decision_function(D_tr[iva]).astype(np.float32)
        inner_tr_logits[f"fold_{fold}"] = z_tr_in

        f_auc = roc_auc_score(y_all[va_idx], oof_logit[va_idx])
        in_auc = roc_auc_score(y_all[tr_idx], z_tr_in)
        print(
            f"  [GLM Fold {fold}] val_AUC={f_auc:.6f} | inner_tr_AUC={in_auc:.6f} | time={time.time()-f_t0:.1f}s",
            flush=True,
        )

    # Full-data refit test logits
    all_idx = np.arange(len(train))
    te_full_tr, _, te_full_te = build_fold_te_matrix(bundle, all_idx, np.array([0]), y_all, seed=SEED + 777)
    D_full = sparse.hstack([X_s_tr, te_full_tr]).tocsr()
    D_full_te = sparse.hstack([X_s_te, te_full_te]).tocsr()
    m_full = LogisticRegression(C=best_c, max_iter=3000, tol=1e-6)
    m_full.fit(D_full, y_all)
    test_refit_logit = m_full.decision_function(D_full_te)

    np.savez(OOF_DIR / "glm_sparse_v1_inner_tr_logits.npz", **inner_tr_logits)
    np.save(OOF_DIR / "glm_sparse_v1_test_refit_logit.npy", test_refit_logit)

    save_oof(
        "glm_sparse_v1",
        logits_to_probs(oof_logit),
        logits_to_probs(test_logit),
        y_all,
        folds=folds,
        meta={"C": best_c, "shape": list(D_tr.shape), "elapsed_sec": time.time() - t0},
        oof_logits=oof_logit,
        test_logits=test_logit,
    )


if __name__ == "__main__":
    main()
