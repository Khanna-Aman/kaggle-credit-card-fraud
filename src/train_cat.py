"""CatBoost variants: depth 3 (cat_fe_d3, 0.95017) and GLM offset (cat_glm_offset, 0.95044).

Run after train_glm.py: python src/train_cat.py
"""
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score

from config import CAT_COLS, OOF_DIR, SEED, TARGET
from features import build_static_features
from lean_ablate import assemble_lean
from utils import load_data, load_folds, logits_to_probs, probs_to_logits, save_oof


def prep_cat_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in CAT_COLS:
        out[c] = out[c].astype(str)
    return out


def run_cat_fe_d3(bundle, y_all, folds):
    t0 = time.time()
    oof_p = np.zeros(len(y_all), dtype=np.float64)
    best_iters = []

    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        X_tr, X_va, _ = assemble_lean(bundle, tr_idx, va_idx, y_all, include_bpe=True, smooth=20.0, te_seed=SEED + fold)
        X_tr = prep_cat_df(X_tr)
        X_va = prep_cat_df(X_va)

        m = CatBoostClassifier(
            iterations=10000,
            learning_rate=0.06,
            depth=3,
            l2_leaf_reg=5.0,
            eval_metric="AUC",
            od_type="Iter",
            od_wait=300,
            random_seed=SEED + fold,
            thread_count=-1,
            verbose=0,
        )
        m.fit(X_tr, y_all[tr_idx], cat_features=CAT_COLS, eval_set=(X_va, y_all[va_idx]), use_best_model=True)
        oof_p[va_idx] = m.predict_proba(X_va)[:, 1]
        best_iters.append(m.get_best_iteration() + 1)
        print(f"  [cat_fe_d3 Fold {fold}] AUC={roc_auc_score(y_all[va_idx], oof_p[va_idx]):.6f} iter={best_iters[-1]}", flush=True)

    n_refit = int(round(np.mean(best_iters) * 1.25))
    all_idx = np.arange(len(y_all))
    X_full, _, X_te_full = assemble_lean(bundle, all_idx, np.array([0]), y_all, include_bpe=True, smooth=20.0, te_seed=SEED + 77)
    X_full = prep_cat_df(X_full)
    X_te_full = prep_cat_df(X_te_full)

    m_full = CatBoostClassifier(
        iterations=n_refit,
        learning_rate=0.06,
        depth=3,
        l2_leaf_reg=5.0,
        random_seed=SEED,
        thread_count=-1,
        verbose=0,
    )
    m_full.fit(X_full, y_all, cat_features=CAT_COLS)
    test_p_refit = m_full.predict_proba(X_te_full)[:, 1]

    save_oof(
        "cat_fe_d3",
        oof_p,
        test_p_refit,
        y_all,
        folds=folds,
        meta={"best_iters": best_iters, "n_refit": n_refit, "elapsed_sec": time.time() - t0},
        oof_logits=probs_to_logits(oof_p),
        test_logits=probs_to_logits(test_p_refit),
    )


def run_cat_glm_offset(bundle, y_all, folds):
    t0 = time.time()
    glm_oof_logit = np.load(OOF_DIR / "glm_sparse_v1_oof_logit.npy")
    glm_refit_logit = np.load(OOF_DIR / "glm_sparse_v1_test_refit_logit.npy")
    glm_inner = np.load(OOF_DIR / "glm_sparse_v1_inner_tr_logits.npz")

    oof_z = np.zeros(len(y_all), dtype=np.float64)
    best_iters = []

    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        z_tr = glm_inner[f"fold_{fold}"].astype(np.float64)
        z_va = glm_oof_logit[va_idx]

        X_tr, X_va, _ = assemble_lean(bundle, tr_idx, va_idx, y_all, include_bpe=True, smooth=20.0, te_seed=SEED + fold)
        X_tr = prep_cat_df(X_tr)
        X_va = prep_cat_df(X_va)

        p_tr = Pool(X_tr, y_all[tr_idx], cat_features=CAT_COLS, baseline=z_tr)
        p_va = Pool(X_va, y_all[va_idx], cat_features=CAT_COLS, baseline=z_va)

        m = CatBoostClassifier(
            iterations=8000,
            learning_rate=0.05,
            depth=3,
            l2_leaf_reg=5.0,
            eval_metric="AUC",
            od_type="Iter",
            od_wait=300,
            random_seed=SEED + fold,
            thread_count=-1,
            verbose=0,
        )
        m.fit(p_tr, eval_set=p_va, use_best_model=True)
        oof_z[va_idx] = m.predict(p_va, prediction_type="RawFormulaVal")
        best_iters.append(m.get_best_iteration() + 1)
        print(f"  [cat_glm_offset Fold {fold}] AUC={roc_auc_score(y_all[va_idx], oof_z[va_idx]):.6f} iter={best_iters[-1]}", flush=True)

    n_refit = int(round(np.mean(best_iters) * 1.25))
    all_idx = np.arange(len(y_all))
    X_full, _, X_te_full = assemble_lean(bundle, all_idx, np.array([0]), y_all, include_bpe=True, smooth=20.0, te_seed=SEED + 88)
    X_full = prep_cat_df(X_full)
    X_te_full = prep_cat_df(X_te_full)

    p_full = Pool(X_full, y_all, cat_features=CAT_COLS, baseline=glm_oof_logit)
    p_te = Pool(X_te_full, cat_features=CAT_COLS, baseline=glm_refit_logit)
    m_full = CatBoostClassifier(
        iterations=n_refit,
        learning_rate=0.05,
        depth=3,
        l2_leaf_reg=5.0,
        random_seed=SEED,
        thread_count=-1,
        verbose=0,
    )
    m_full.fit(p_full)
    test_z_refit = m_full.predict(p_te, prediction_type="RawFormulaVal")

    save_oof(
        "cat_glm_offset",
        logits_to_probs(oof_z),
        logits_to_probs(test_z_refit),
        y_all,
        folds=folds,
        meta={"best_iters": best_iters, "n_refit": n_refit, "elapsed_sec": time.time() - t0},
        oof_logits=oof_z,
        test_logits=test_z_refit,
    )


def main():
    train, test = load_data()
    folds = load_folds(5)
    y_all = train[TARGET].astype(np.int32).to_numpy()
    bundle = build_static_features(train, test, force=False)

    run_cat_fe_d3(bundle, y_all, folds)
    if (OOF_DIR / "glm_sparse_v1_oof_logit.npy").exists():
        run_cat_glm_offset(bundle, y_all, folds)


if __name__ == "__main__":
    main()
