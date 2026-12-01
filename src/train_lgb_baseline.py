"""Baseline: depth-2 LightGBM on the 24 raw columns (lgb_raw_d2, OOF AUC 0.94812).

Run: python src/train_lgb_baseline.py [--submit]
"""
import argparse
import time

import lightgbm as lgb
import numpy as np

from config import ALL_FEATURES, CAT_COLS, SEED, TARGET
from utils import load_data, load_folds, make_submission, probs_to_logits, save_oof, submit_to_kaggle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit", action="store_true", help="also submit to Kaggle (needs the Kaggle CLI)")
    args = parser.parse_args()
    t0 = time.time()
    train, test = load_data()
    folds = load_folds(5)
    y = train[TARGET].astype(np.int32).values

    X = train[ALL_FEATURES].copy()
    X_test = test[ALL_FEATURES].copy()
    for c in CAT_COLS:
        X[c] = X[c].astype("category")
        X_test[c] = X_test[c].astype("category")

    oof = np.zeros(len(train), dtype=np.float64)
    test_pred = np.zeros(len(test), dtype=np.float64)
    best_iters = []

    params = dict(
        n_estimators=20000,
        learning_rate=0.05,
        max_depth=2,
        num_leaves=4,
        max_bin=1023,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=1.0,
        n_jobs=-1,
        random_state=SEED,
        verbose=-1,
    )

    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X.iloc[tr_idx],
            y[tr_idx],
            eval_set=[(X.iloc[va_idx], y[va_idx])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(200, verbose=False)],
        )
        oof[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
        test_pred += model.predict_proba(X_test)[:, 1] / 5.0
        best_iters.append(model.best_iteration_)
        print(f"  Fold {fold} best_iter={model.best_iteration_}")

    elapsed = time.time() - t0
    oof_auc = save_oof(
        "lgb_raw_d2",
        oof,
        test_pred,
        y,
        folds=folds,
        meta={"params": params, "best_iters": best_iters, "elapsed_sec": elapsed},
        oof_logits=probs_to_logits(oof),
        test_logits=probs_to_logits(test_pred),
    )
    print(f"Elapsed: {elapsed:.1f}s | Mean best_iter: {np.mean(best_iters):.0f}")

    sub_path = make_submission("sub01_lgb_raw_d2", test_pred)
    if args.submit:
        submit_to_kaggle(sub_path, f"Sub1: lgb_raw_d2 baseline | 5fold OOF={oof_auc:.6f}")


if __name__ == "__main__":
    main()
