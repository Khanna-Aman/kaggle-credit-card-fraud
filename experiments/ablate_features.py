"""Experiment: feature-group ablation (groups A-D) with a shallow LightGBM on the frozen folds (rows FE1-FE5 in docs/results.md).
Groups C and D lowered CV, so the final models use the lean set in src/lean_ablate.py.
"""
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import ORIG_DIR, SEED, TARGET
from features import assemble_fold_features, build_static_features
from utils import load_data, load_folds

ORIG_CSV = ORIG_DIR / "uditjain2026" / "credit_card_fraud_2026.csv"


def eval_5fold_lgb(bundle, y_all, folds, groups, tag):
    t0 = time.time()
    oof = np.zeros(len(y_all), dtype=np.float64)
    iters = []
    params = dict(
        n_estimators=10000,
        learning_rate=0.05,
        max_depth=2,
        num_leaves=4,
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
        X_tr, X_va, _ = assemble_fold_features(bundle, tr_idx, va_idx, y_all, groups=groups)
        m = lgb.LGBMClassifier(**params)
        m.fit(
            X_tr,
            y_all[tr_idx],
            eval_set=[(X_va, y_all[va_idx])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(150, verbose=False)],
        )
        oof[va_idx] = m.predict_proba(X_va)[:, 1]
        iters.append(m.best_iteration_)

    auc = roc_auc_score(y_all, oof)
    fold_aucs = [roc_auc_score(y_all[folds == f], oof[folds == f]) for f in range(5)]
    print(
        f"[ablate:{tag}] 5-fold OOF AUC = {auc:.6f} | folds={[round(a,6) for a in fold_aucs]} "
        f"| n_feats={X_tr.shape[1]} | mean_iter={np.mean(iters):.0f} | time={time.time()-t0:.1f}s",
        flush=True,
    )
    return auc, X_tr.shape[1]


def main():
    train, test = load_data()
    folds = load_folds(5)
    y_all = train[TARGET].astype(np.int32).to_numpy()
    bundle = build_static_features(train, test, force=False)

    configs = [
        ("A", ("A",)),
        ("A+B", ("A", "B")),
        ("A+B+C", ("A", "B", "C")),
        ("A+B+C+D", ("A", "B", "C", "D")),
    ]
    results = {}
    for tag, grps in configs:
        auc, nf = eval_5fold_lgb(bundle, y_all, folds, grps, tag)
        results[tag] = (auc, nf)

    # Also test dropping group C if C hurts, i.e., A+B+D
    if results["A+B+C"][0] < results["A+B"][0]:
        print("[ablate] Group C reduced CV! Testing A+B+D without C...", flush=True)
        eval_5fold_lgb(bundle, y_all, folds, ("A", "B", "D"), "A+B+D")


if __name__ == "__main__":
    main()
