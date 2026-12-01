"""XGBoost variants: depth 2 (xgb_fe_d2, 0.95042), GLM offset (xgb_glm_offset, 0.95040), loss-guided (xgb_lossguide, 0.94871).

Run after train_glm.py: python src/train_xgb.py
"""
import time

import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from config import OOF_DIR, SEED, TARGET
from features import build_static_features
from lean_ablate import assemble_lean
from utils import load_data, load_folds, logits_to_probs, probs_to_logits, save_oof


def run_xgb_fe_d2(bundle, y_all, folds):
    t0 = time.time()
    oof_p = np.zeros(len(y_all), dtype=np.float64)
    test_p_cv = np.zeros(len(bundle["raw_te"]), dtype=np.float64)
    best_iters = []

    prm = dict(
        learning_rate=0.03,
        max_depth=2,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=2.0,
        max_bin=256,
        tree_method="hist",
        device="cpu",
        enable_categorical=True,
        max_cat_to_onehot=1,
        eval_metric="auc",
        n_jobs=-1,
        random_state=SEED,
    )

    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        X_tr, X_va, X_te = assemble_lean(bundle, tr_idx, va_idx, y_all, include_bpe=True, smooth=20.0, te_seed=SEED + fold)
        m = xgb.XGBClassifier(n_estimators=20000, early_stopping_rounds=300, **prm)
        m.fit(X_tr, y_all[tr_idx], eval_set=[(X_va, y_all[va_idx])], verbose=False)
        oof_p[va_idx] = m.predict_proba(X_va)[:, 1]
        test_p_cv += m.predict_proba(X_te)[:, 1] / 5.0
        best_iters.append(m.best_iteration + 1)
        print(f"  [xgb_fe_d2 Fold {fold}] AUC={roc_auc_score(y_all[va_idx], oof_p[va_idx]):.6f} iter={m.best_iteration+1}", flush=True)

    # Full-data refit
    n_refit = int(round(np.mean(best_iters) * 1.25))
    all_idx = np.arange(len(y_all))
    X_full, _, X_te_full = assemble_lean(bundle, all_idx, np.array([0]), y_all, include_bpe=True, smooth=20.0, te_seed=SEED + 77)
    m_full = xgb.XGBClassifier(n_estimators=n_refit, **prm)
    m_full.fit(X_full, y_all, verbose=False)
    test_p_refit = m_full.predict_proba(X_te_full)[:, 1]

    save_oof(
        "xgb_fe_d2",
        oof_p,
        test_p_refit,
        y_all,
        folds=folds,
        meta={"best_iters": best_iters, "n_refit": n_refit, "elapsed_sec": time.time() - t0},
        oof_logits=probs_to_logits(oof_p),
        test_logits=probs_to_logits(test_p_refit),
    )
    np.save(OOF_DIR / "xgb_fe_d2_test_cvavg.npy", test_p_cv)


def run_xgb_glm_offset(bundle, y_all, folds):
    t0 = time.time()
    glm_oof_logit = np.load(OOF_DIR / "glm_sparse_v1_oof_logit.npy")
    glm_refit_logit = np.load(OOF_DIR / "glm_sparse_v1_test_refit_logit.npy")
    glm_inner = np.load(OOF_DIR / "glm_sparse_v1_inner_tr_logits.npz")

    oof_z = np.zeros(len(y_all), dtype=np.float64)
    best_iters = []
    prm = dict(
        learning_rate=0.02,
        max_depth=2,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=2.0,
        max_bin=256,
        tree_method="hist",
        device="cpu",
        enable_categorical=True,
        max_cat_to_onehot=1,
        eval_metric="auc",
        n_jobs=-1,
        random_state=SEED,
    )

    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        z_tr = glm_inner[f"fold_{fold}"].astype(np.float64)
        z_va = glm_oof_logit[va_idx]
        X_tr, X_va, _ = assemble_lean(bundle, tr_idx, va_idx, y_all, include_bpe=True, smooth=20.0, te_seed=SEED + fold)
        m = xgb.XGBClassifier(n_estimators=15000, early_stopping_rounds=300, **prm)
        m.fit(X_tr, y_all[tr_idx], base_margin=z_tr, eval_set=[(X_va, y_all[va_idx])], base_margin_eval_set=[z_va], verbose=False)
        it = m.best_iteration + 1
        best_iters.append(it)
        oof_z[va_idx] = m.predict(X_va, base_margin=z_va, output_margin=True, iteration_range=(0, it))
        print(f"  [xgb_glm_offset Fold {fold}] AUC={roc_auc_score(y_all[va_idx], oof_z[va_idx]):.6f} iter={it}", flush=True)

    n_refit = int(round(np.mean(best_iters) * 1.25))
    all_idx = np.arange(len(y_all))
    X_full, _, X_te_full = assemble_lean(bundle, all_idx, np.array([0]), y_all, include_bpe=True, smooth=20.0, te_seed=SEED + 88)
    m_full = xgb.XGBClassifier(n_estimators=n_refit, **prm)
    m_full.fit(X_full, y_all, base_margin=glm_oof_logit, verbose=False)
    test_z_refit = m_full.predict(X_te_full, base_margin=glm_refit_logit, output_margin=True)

    save_oof(
        "xgb_glm_offset",
        logits_to_probs(oof_z),
        logits_to_probs(test_z_refit),
        y_all,
        folds=folds,
        meta={"best_iters": best_iters, "n_refit": n_refit, "elapsed_sec": time.time() - t0},
        oof_logits=oof_z,
        test_logits=test_z_refit,
    )


def run_xgb_lossguide(bundle, y_all, folds):
    t0 = time.time()
    oof_p = np.zeros(len(y_all), dtype=np.float64)
    best_iters = []
    prm = dict(
        learning_rate=0.02,
        max_depth=0,
        max_leaves=16,
        grow_policy="lossguide",
        min_child_weight=50,
        subsample=0.75,
        colsample_bytree=0.45,
        reg_lambda=10.0,
        reg_alpha=2.0,
        max_bin=256,
        tree_method="hist",
        device="cpu",
        enable_categorical=True,
        eval_metric="auc",
        n_jobs=-1,
        random_state=SEED + 11,
    )
    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        X_tr, X_va, _ = assemble_lean(bundle, tr_idx, va_idx, y_all, include_bpe=True, smooth=20.0, te_seed=SEED + fold)
        m = xgb.XGBClassifier(n_estimators=15000, early_stopping_rounds=250, **prm)
        m.fit(X_tr, y_all[tr_idx], eval_set=[(X_va, y_all[va_idx])], verbose=False)
        oof_p[va_idx] = m.predict_proba(X_va)[:, 1]
        best_iters.append(m.best_iteration + 1)
        print(f"  [xgb_lossguide Fold {fold}] AUC={roc_auc_score(y_all[va_idx], oof_p[va_idx]):.6f} iter={m.best_iteration+1}", flush=True)

    n_refit = int(round(np.mean(best_iters) * 1.25))
    all_idx = np.arange(len(y_all))
    X_full, _, X_te_full = assemble_lean(bundle, all_idx, np.array([0]), y_all, include_bpe=True, smooth=20.0, te_seed=SEED + 99)
    m_full = xgb.XGBClassifier(n_estimators=n_refit, **prm)
    m_full.fit(X_full, y_all, verbose=False)
    test_p_refit = m_full.predict_proba(X_te_full)[:, 1]

    save_oof(
        "xgb_lossguide",
        oof_p,
        test_p_refit,
        y_all,
        folds=folds,
        meta={"best_iters": best_iters, "n_refit": n_refit, "elapsed_sec": time.time() - t0},
        oof_logits=probs_to_logits(oof_p),
        test_logits=probs_to_logits(test_p_refit),
    )


def main():
    train, test = load_data()
    folds = load_folds(5)
    y_all = train[TARGET].astype(np.int32).to_numpy()
    bundle = build_static_features(train, test, force=False)

    run_xgb_fe_d2(bundle, y_all, folds)
    if (OOF_DIR / "glm_sparse_v1_oof_logit.npy").exists():
        run_xgb_glm_offset(bundle, y_all, folds)
    run_xgb_lossguide(bundle, y_all, folds)


if __name__ == "__main__":
    main()
