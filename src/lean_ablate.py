"""The lean feature set used by most own models: raw columns + truncated-digit and BPE-token target encodings.

assemble_lean() is imported by the model trainers. Running this file repeats the ablation that chose the set
(rows FE6-FE9 in docs/results.md).
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import ALL_FEATURES, SEED, TARGET
from features import build_static_features, compute_nested_te_block
from utils import load_data, load_folds


def assemble_lean(bundle, tr_idx, va_idx, y_all, include_bpe=True, smooth=20.0, te_seed=SEED):
    y_tr = y_all[tr_idx]
    tr_raw = bundle["raw_tr"].iloc[tr_idx].reset_index(drop=True)
    va_raw = bundle["raw_tr"].iloc[va_idx].reset_index(drop=True)
    te_raw = bundle["raw_te"].reset_index(drop=True)

    cents_cols = [c for c in bundle["b_num_tr"].columns if c.startswith("cents_")]
    tr_parts = [tr_raw, bundle["b_num_tr"][cents_cols].iloc[tr_idx].reset_index(drop=True)]
    va_parts = [va_raw, bundle["b_num_tr"][cents_cols].iloc[va_idx].reset_index(drop=True)]
    te_parts = [te_raw, bundle["b_num_te"][cents_cols].reset_index(drop=True)]

    ka_cols = ALL_FEATURES
    kb_cols = [c for c in bundle["b_keys_tr"].columns if not c.startswith("bpe_")]
    if include_bpe:
        kb_cols = list(bundle["b_keys_tr"].columns)

    keys_tr = pd.concat(
        [bundle["a_keys_tr"][ka_cols].iloc[tr_idx].reset_index(drop=True),
         bundle["b_keys_tr"][kb_cols].iloc[tr_idx].reset_index(drop=True)],
        axis=1,
    )
    keys_va = pd.concat(
        [bundle["a_keys_tr"][ka_cols].iloc[va_idx].reset_index(drop=True),
         bundle["b_keys_tr"][kb_cols].iloc[va_idx].reset_index(drop=True)],
        axis=1,
    )
    keys_te = pd.concat(
        [bundle["a_keys_te"][ka_cols].reset_index(drop=True),
         bundle["b_keys_te"][kb_cols].reset_index(drop=True)],
        axis=1,
    )

    te_tr, te_va, te_te = compute_nested_te_block(
        keys_tr, y_tr, keys_va, keys_te, smooths=(smooth,), seed=te_seed, prefix="te"
    )
    tr_parts.append(te_tr)
    va_parts.append(te_va)
    te_parts.append(te_te)

    return pd.concat(tr_parts, axis=1), pd.concat(va_parts, axis=1), pd.concat(te_parts, axis=1)


def run_ablation(bundle, y_all, folds, tag, num_leaves=4, **kwargs):
    t0 = time.time()
    oof = np.zeros(len(y_all), dtype=np.float64)
    iters = []
    params = dict(
        n_estimators=15000,
        learning_rate=0.03,
        max_depth=2,
        num_leaves=num_leaves,
        max_bin=255,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_lambda=1.0,
        n_jobs=-1,
        random_state=SEED,
        verbose=-1,
    )
    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        X_tr, X_va, _ = assemble_lean(bundle, tr_idx, va_idx, y_all, **kwargs)
        m = lgb.LGBMClassifier(**params)
        m.fit(
            X_tr,
            y_all[tr_idx],
            eval_set=[(X_va, y_all[va_idx])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(250, verbose=False)],
        )
        oof[va_idx] = m.predict_proba(X_va)[:, 1]
        iters.append(m.best_iteration_)

    auc = roc_auc_score(y_all, oof)
    fold_aucs = [roc_auc_score(y_all[folds == f], oof[folds == f]) for f in range(5)]
    print(
        f"[lean:{tag}] 5-fold OOF AUC = {auc:.6f} | folds={[round(a,6) for a in fold_aucs]} "
        f"| n_feats={X_tr.shape[1]} | mean_iter={np.mean(iters):.0f} | time={time.time()-t0:.1f}s",
        flush=True,
    )
    return auc


def main():
    train, test = load_data()
    folds = load_folds(5)
    y_all = train[TARGET].astype(np.int32).to_numpy()
    bundle = build_static_features(train, test, force=False)

    run_ablation(bundle, y_all, folds, "dig_l4", num_leaves=4, include_bpe=False, smooth=20.0)
    run_ablation(bundle, y_all, folds, "dig_bpe_l4", num_leaves=4, include_bpe=True, smooth=20.0)
    run_ablation(bundle, y_all, folds, "dig_bpe_l3", num_leaves=3, include_bpe=True, smooth=20.0)
    run_ablation(bundle, y_all, folds, "dig_bpe_s100_l3", num_leaves=3, include_bpe=True, smooth=100.0)


if __name__ == "__main__":
    main()
