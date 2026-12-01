"""Experiment: early nested blends of our own models (logistic, probit, Powell AUC weights) plus zero-fraud zones.
Superseded by the wide stack in src/stack.py.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import BOOL_COLS, OOF_DIR, TARGET
from utils import load_data, load_folds, logits_to_probs, make_submission, probs_to_logits, save_oof, submit_to_kaggle


def load_all_models() -> dict[str, dict[str, np.ndarray]]:
    models = {}
    for meta_path in sorted(OOF_DIR.glob("*_meta.json")):
        name = meta_path.name.replace("_meta.json", "")
        oof_p = np.load(OOF_DIR / f"{name}_oof.npy")
        test_p = np.load(OOF_DIR / f"{name}_test.npy")
        if (OOF_DIR / f"{name}_oof_logit.npy").exists():
            oof_z = np.load(OOF_DIR / f"{name}_oof_logit.npy")
            test_z = np.load(OOF_DIR / f"{name}_test_logit.npy")
        else:
            oof_z = probs_to_logits(oof_p)
            test_z = probs_to_logits(test_p)
        models[name] = {"oof_p": oof_p, "test_p": test_p, "oof_z": oof_z, "test_z": test_z}
    return models


def rank_probit(x: np.ndarray) -> np.ndarray:
    u = (rankdata(x) - 0.5) / len(x)
    return norm.ppf(np.clip(u, 1e-6, 1.0 - 1e-6))


def nested_logreg_blend(Z_oof: np.ndarray, Z_test: np.ndarray, y: np.ndarray, folds: np.ndarray, C: float = 0.05):
    oof_blend = np.zeros(len(y), dtype=np.float64)
    test_blend = np.zeros(len(Z_test), dtype=np.float64)
    coefs = []
    for f in range(5):
        tr = folds != f
        va = folds == f
        m = LogisticRegression(C=C, max_iter=2000)
        m.fit(Z_oof[tr], y[tr])
        oof_blend[va] = m.decision_function(Z_oof[va])
        test_blend += m.decision_function(Z_test) / 5.0
        coefs.append(m.coef_[0])
    return oof_blend, test_blend, np.mean(coefs, axis=0)


def nested_powell_auc_blend(Z_oof: np.ndarray, Z_test: np.ndarray, y: np.ndarray, folds: np.ndarray):
    oof_blend = np.zeros(len(y), dtype=np.float64)
    test_blend = np.zeros(len(Z_test), dtype=np.float64)
    M = Z_oof.shape[1]
    weights = []
    for f in range(5):
        tr = folds != f
        va = folds == f
        # Subsample 250k from tr for fast Powell optimization
        rng = np.random.default_rng(42 + f)
        sub = rng.choice(np.where(tr)[0], size=min(250000, tr.sum()), replace=False)
        X_sub, y_sub = Z_oof[sub], y[sub]

        def obj(w, X_sub=X_sub, y_sub=y_sub):
            w_norm = np.maximum(w, 0.0)
            if w_norm.sum() <= 1e-8:
                return 0.0
            return -roc_auc_score(y_sub, X_sub @ (w_norm / w_norm.sum()))

        res = minimize(obj, np.ones(M) / M, method="Powell", options={"maxiter": 600, "ftol": 1e-6})
        w = np.maximum(res.x, 0.0)
        w /= max(w.sum(), 1e-8)
        oof_blend[va] = Z_oof[va] @ w
        test_blend += (Z_test @ w) / 5.0
        weights.append(w)
    return oof_blend, test_blend, np.mean(weights, axis=0)


def apply_nested_zero_fraud_zones(oof_score: np.ndarray, test_score: np.ndarray, train_df: pd.DataFrame, test_df: pd.DataFrame, y: np.ndarray, folds: np.ndarray):
    """Strictly nested check: push rows below fold-specific zero-fraud merchant_risk_score floor to minimum rank."""
    mrs_tr = train_df["merchant_risk_score"].to_numpy()
    mrs_te = test_df["merchant_risk_score"].to_numpy()
    vel_tr = train_df["velocity_score"].to_numpy()
    vel_te = test_df["velocity_score"].to_numpy()
    clean_tr = ((train_df["cvv_retry_count"] == 0) & (train_df["prior_disputes"] == 0) & (~train_df[BOOL_COLS].astype(bool).any(axis=1))).to_numpy()
    clean_te = ((test_df["cvv_retry_count"] == 0) & (test_df["prior_disputes"] == 0) & (~test_df[BOOL_COLS].astype(bool).any(axis=1))).to_numpy()

    oof_rank = (rankdata(oof_score) - 0.5) / len(oof_score)
    test_rank = (rankdata(test_score) - 0.5) / len(test_score)

    oof_pp = oof_rank.copy()
    test_zones = np.zeros(len(test_df), dtype=bool)
    for f in range(5):
        tr = folds != f
        va = folds == f
        floor_global = float(mrs_tr[tr & (y == 1)].min()) * 0.98
        floor_clean_v4 = float(mrs_tr[tr & (y == 1) & clean_tr & (vel_tr <= 4.0)].min()) * 0.98 if (tr & (y == 1) & clean_tr & (vel_tr <= 4.0)).sum() >= 5 else -1.0
        va_z = (mrs_tr[va] < floor_global) | (clean_tr[va] & (vel_tr[va] <= 4.0) & (mrs_tr[va] < floor_clean_v4))
        oof_pp[va] = np.where(va_z, oof_rank[va] * 0.01, oof_rank[va])
        if f == 0:
            g_floor = float(mrs_tr[y == 1].min()) * 0.98
            c_floor = float(mrs_tr[(y == 1) & clean_tr & (vel_tr <= 4.0)].min()) * 0.98
            test_zones = (mrs_te < g_floor) | (clean_te & (vel_te <= 4.0) & (mrs_te < c_floor))

    test_pp = np.where(test_zones, test_rank * 0.01, test_rank)
    return oof_pp, test_pp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit_name", type=str, default="")
    parser.add_argument("--ref_sub", type=str, default="")
    args = parser.parse_args()

    train, test = load_data()
    folds = load_folds(5)
    y = train[TARGET].astype(np.int32).to_numpy()
    models = load_all_models()
    names = sorted(models.keys())

    print("=== INDIVIDUAL MODEL 5-FOLD OOF AUCs ===")
    for n in names:
        auc = roc_auc_score(y, models[n]["oof_p"])
        print(f"  {n:24s}: {auc:.6f}")

    # Pairwise Spearman rank correlations
    print("\n=== PAIRWISE OOF SPEARMAN RANK CORRELATIONS ===")
    ranks_df = pd.DataFrame({n: rankdata(models[n]["oof_p"]) for n in names})
    print(ranks_df.corr(method="spearman").round(4).to_string())

    Z_oof = np.column_stack([models[n]["oof_z"] for n in names])
    Z_test = np.column_stack([models[n]["test_z"] for n in names])
    P_oof = np.column_stack([rank_probit(models[n]["oof_p"]) for n in names])
    P_test = np.column_stack([rank_probit(models[n]["test_p"]) for n in names])

    candidates = {}
    for C in [0.005, 0.02, 0.1]:
        o_lr, t_lr, coefs = nested_logreg_blend(Z_oof, Z_test, y, folds, C=C)
        auc_lr = roc_auc_score(y, o_lr)
        f_aucs = [roc_auc_score(y[folds == f], o_lr[folds == f]) for f in range(5)]
        print(f"\n[Nested LogReg Logit C={C}] OOF AUC={auc_lr:.6f} | folds={[round(a,6) for a in f_aucs]}")
        print("  coefs:", dict(zip(names, np.round(coefs, 4), strict=True)))
        candidates[f"logreg_logit_C{C}"] = (auc_lr, logits_to_probs(o_lr), logits_to_probs(t_lr))

        o_pr, t_pr, coefs_p = nested_logreg_blend(P_oof, P_test, y, folds, C=C)
        auc_pr = roc_auc_score(y, o_pr)
        print(f"[Nested LogReg Probit C={C}] OOF AUC={auc_pr:.6f}")
        candidates[f"logreg_probit_C{C}"] = (auc_pr, logits_to_probs(o_pr), logits_to_probs(t_pr))

    o_pw, t_pw, w_pw = nested_powell_auc_blend(Z_oof, Z_test, y, folds)
    auc_pw = roc_auc_score(y, o_pw)
    print(f"\n[Nested Powell Logit Blend] OOF AUC={auc_pw:.6f}")
    print("  weights:", dict(zip(names, np.round(w_pw, 4), strict=True)))
    candidates["powell_logit"] = (auc_pw, logits_to_probs(o_pw), logits_to_probs(t_pw))

    best_key = max(candidates, key=lambda k: candidates[k][0])
    best_auc, best_oof, best_test = candidates[best_key]
    print(f"\n>>> BEST NESTED ENSEMBLE: {best_key} -> OOF AUC = {best_auc:.6f}")

    # Test nested zero-fraud zone post-processing
    oof_pp, test_pp = apply_nested_zero_fraud_zones(best_oof, best_test, train, test, y, folds)
    pp_auc = roc_auc_score(y, oof_pp)
    fold_wins = sum(
        roc_auc_score(y[folds == f], oof_pp[folds == f]) > roc_auc_score(y[folds == f], best_oof[folds == f])
        for f in range(5)
    )
    print(f"[Zero-Fraud Zone Post-Proc] OOF AUC = {pp_auc:.6f} (delta={pp_auc - best_auc:+.6f}, {fold_wins}/5 folds improved)")

    final_oof = oof_pp if (pp_auc > best_auc and fold_wins >= 4) else best_oof
    final_test = test_pp if (pp_auc > best_auc and fold_wins >= 4) else best_test

    save_oof("ensemble_v1", final_oof, final_test, y, folds=folds, meta={"best_key": best_key, "pp_used": pp_auc > best_auc and fold_wins >= 4})

    if args.submit_name:
        sub_path = make_submission(args.submit_name, final_test, ref_sub_path=args.ref_sub or None)
        submit_to_kaggle(sub_path, f"{args.submit_name} | 5fold OOF={roc_auc_score(y, final_oof):.6f}")


if __name__ == "__main__":
    main()
