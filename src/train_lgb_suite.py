"""LightGBM variants: boosting from the GLM's logits as an offset (lgb_glm_offset, 0.95043) and extra-trees (lgb_extra_trees, 0.94987).

Run after train_glm.py: python src/train_lgb_suite.py
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import OOF_DIR, SEED, TARGET
from features import build_static_features
from lean_ablate import assemble_lean
from utils import load_data, load_folds, logits_to_probs, probs_to_logits, save_oof


def run_lgb_glm_offset(bundle, y_all, folds):
    t0 = time.time()
    glm_oof_logit = np.load(OOF_DIR / "glm_sparse_v1_oof_logit.npy")
    glm_refit_logit = np.load(OOF_DIR / "glm_sparse_v1_test_refit_logit.npy")
    glm_inner = np.load(OOF_DIR / "glm_sparse_v1_inner_tr_logits.npz")

    oof_z = np.zeros(len(y_all), dtype=np.float64)
    best_iters = []
    params = dict(
        n_estimators=15000,
        learning_rate=0.02,
        max_depth=2,
        num_leaves=3,
        max_bin=255,
        min_child_samples=150,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_lambda=5.0,
        n_jobs=-1,
        random_state=SEED,
        verbose=-1,
    )

    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        z_tr = glm_inner[f"fold_{fold}"].astype(np.float64)
        z_va = glm_oof_logit[va_idx]

        X_tr, X_va, _ = assemble_lean(bundle, tr_idx, va_idx, y_all, include_bpe=True, smooth=20.0, te_seed=SEED + fold)
        m = lgb.LGBMClassifier(**params)
        m.fit(
            X_tr,
            y_all[tr_idx],
            init_score=z_tr,
            eval_set=[(X_va, y_all[va_idx])],
            eval_init_score=[z_va],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(300, verbose=False)],
        )
        it = m.best_iteration_
        best_iters.append(it)
        oof_z[va_idx] = m.predict(X_va, raw_score=True, num_iteration=it) + z_va
        print(f"  [lgb_glm_offset Fold {fold}] AUC={roc_auc_score(y_all[va_idx], oof_z[va_idx]):.6f} iter={it}", flush=True)

    n_refit = int(round(np.mean(best_iters) * 1.25))
    all_idx = np.arange(len(y_all))
    X_full, _, X_te_full = assemble_lean(bundle, all_idx, np.array([0]), y_all, include_bpe=True, smooth=20.0, te_seed=SEED + 77)
    refit_params = {**params, "n_estimators": n_refit}
    m_full = lgb.LGBMClassifier(**refit_params)
    m_full.fit(X_full, y_all, init_score=glm_oof_logit)
    test_z_refit = m_full.predict(X_te_full, raw_score=True) + glm_refit_logit

    save_oof(
        "lgb_glm_offset",
        logits_to_probs(oof_z),
        logits_to_probs(test_z_refit),
        y_all,
        folds=folds,
        meta={"best_iters": best_iters, "n_refit": n_refit, "elapsed_sec": time.time() - t0},
        oof_logits=oof_z,
        test_logits=test_z_refit,
    )


def run_lgb_extra_trees(bundle, y_all, folds):
    t0 = time.time()
    oof_p = np.zeros(len(y_all), dtype=np.float64)
    best_iters = []
    params = dict(
        n_estimators=15000,
        learning_rate=0.03,
        extra_trees=True,
        max_depth=5,
        num_leaves=16,
        max_bin=255,
        min_child_samples=250,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.45,
        reg_lambda=10.0,
        reg_alpha=2.0,
        n_jobs=-1,
        random_state=SEED + 33,
        verbose=-1,
    )

    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        X_tr, X_va, _ = assemble_lean(bundle, tr_idx, va_idx, y_all, include_bpe=True, smooth=20.0, te_seed=SEED + fold)
        m = lgb.LGBMClassifier(**params)
        m.fit(
            X_tr,
            y_all[tr_idx],
            eval_set=[(X_va, y_all[va_idx])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(250, verbose=False)],
        )
        oof_p[va_idx] = m.predict_proba(X_va)[:, 1]
        best_iters.append(m.best_iteration_)
        print(f"  [lgb_extra_trees Fold {fold}] AUC={roc_auc_score(y_all[va_idx], oof_p[va_idx]):.6f} iter={m.best_iteration_}", flush=True)

    n_refit = int(round(np.mean(best_iters) * 1.25))
    all_idx = np.arange(len(y_all))
    X_full, _, X_te_full = assemble_lean(bundle, all_idx, np.array([0]), y_all, include_bpe=True, smooth=20.0, te_seed=SEED + 88)
    m_full = lgb.LGBMClassifier(**{**params, "n_estimators": n_refit})
    m_full.fit(X_full, y_all)
    test_p_refit = m_full.predict_proba(X_te_full)[:, 1]

    save_oof(
        "lgb_extra_trees",
        oof_p,
        test_p_refit,
        y_all,
        folds=folds,
        meta={"best_iters": best_iters, "n_refit": n_refit, "elapsed_sec": time.time() - t0},
        oof_logits=probs_to_logits(oof_p),
        test_logits=probs_to_logits(test_p_refit),
    )


def run_lgb_plus_lm(bundle, y_all, folds):
    t0 = time.time()
    oof_cols = np.load(OOF_DIR / "lm_tf_v1_oof_cols.npy")
    test_cols = np.load(OOF_DIR / "lm_tf_v1_test_cols.npy")
    lm_cols_names = [f"lm_llr_{i}" for i in range(oof_cols.shape[1])]

    oof_p = np.zeros(len(y_all), dtype=np.float64)
    test_p = np.zeros(len(test_cols), dtype=np.float64)
    best_iters = []
    params = dict(
        n_estimators=15000,
        learning_rate=0.03,
        max_depth=2,
        num_leaves=4,
        max_bin=255,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_lambda=2.0,
        n_jobs=-1,
        random_state=SEED + 55,
        verbose=-1,
    )

    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        X_tr, X_va, X_te = assemble_lean(bundle, tr_idx, va_idx, y_all, include_bpe=True, smooth=20.0, te_seed=SEED + fold)
        X_tr = pd.concat([X_tr, pd.DataFrame(oof_cols[tr_idx], columns=lm_cols_names)], axis=1)
        X_va = pd.concat([X_va, pd.DataFrame(oof_cols[va_idx], columns=lm_cols_names)], axis=1)
        X_te = pd.concat([X_te, pd.DataFrame(test_cols, columns=lm_cols_names)], axis=1)

        m = lgb.LGBMClassifier(**params)
        m.fit(
            X_tr,
            y_all[tr_idx],
            eval_set=[(X_va, y_all[va_idx])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(250, verbose=False)],
        )
        oof_p[va_idx] = m.predict_proba(X_va)[:, 1]
        test_p += m.predict_proba(X_te)[:, 1] / 5.0
        best_iters.append(m.best_iteration_)
        print(f"  [lgb_plus_lm Fold {fold}] AUC={roc_auc_score(y_all[va_idx], oof_p[va_idx]):.6f} iter={m.best_iteration_}", flush=True)

    save_oof(
        "lgb_plus_lm",
        oof_p,
        test_p,
        y_all,
        folds=folds,
        meta={"best_iters": best_iters, "elapsed_sec": time.time() - t0},
        oof_logits=probs_to_logits(oof_p),
        test_logits=probs_to_logits(test_p),
    )


def main():
    train, test = load_data()
    folds = load_folds(5)
    y_all = train[TARGET].astype(np.int32).to_numpy()
    bundle = build_static_features(train, test, force=False)

    if (OOF_DIR / "glm_sparse_v1_oof_logit.npy").exists():
        run_lgb_glm_offset(bundle, y_all, folds)
    run_lgb_extra_trees(bundle, y_all, folds)
    if (OOF_DIR / "lm_tf_v1_oof_cols.npy").exists():
        run_lgb_plus_lm(bundle, y_all, folds)


if __name__ == "__main__":
    main()
