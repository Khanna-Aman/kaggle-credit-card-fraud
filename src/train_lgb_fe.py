"""Shallow LightGBM (3 leaves) on the lean feature set, 3 seeds, refit on all rows (lgb_fe_lean_l3_bag3, OOF AUC 0.95072).

Run: python src/train_lgb_fe.py [--submit]
"""
import argparse
import time

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

from config import OOF_DIR, SEED, SUB_DIR, TARGET
from features import assemble_fold_features, build_static_features
from lean_ablate import assemble_lean
from utils import load_data, load_folds, make_submission, probs_to_logits, save_oof, submit_to_kaggle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["lean", "ab"], default="lean")
    parser.add_argument("--num_leaves", type=int, default=3)
    parser.add_argument("--smooth", type=float, default=20.0)
    parser.add_argument("--n_seeds", type=int, default=3)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    train, test = load_data()
    folds = load_folds(5)
    y_all = train[TARGET].astype(np.int32).to_numpy()
    bundle = build_static_features(train, test, force=False)

    oof_p = np.zeros(len(train), dtype=np.float64)
    test_p_cv = np.zeros(len(test), dtype=np.float64)
    all_iters = []

    base_params = dict(
        n_estimators=20000,
        learning_rate=0.03,
        max_depth=2 if args.num_leaves <= 4 else 3,
        num_leaves=args.num_leaves,
        max_bin=255,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_lambda=1.0,
        n_jobs=-1,
        verbose=-1,
    )

    def get_frames(tr_idx, va_idx, te_seed):
        if args.mode == "lean":
            return assemble_lean(bundle, tr_idx, va_idx, y_all, include_bpe=True, smooth=args.smooth, te_seed=te_seed)
        return assemble_fold_features(bundle, tr_idx, va_idx, y_all, groups=("A", "B"), te_seed=te_seed)

    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        va_bag = np.zeros(len(va_idx), dtype=np.float64)
        te_bag = np.zeros(len(test), dtype=np.float64)

        for s in range(args.n_seeds):
            X_tr, X_va, X_te = get_frames(tr_idx, va_idx, SEED + fold * 10 + s)
            m = lgb.LGBMClassifier(**base_params, random_state=SEED + s)
            m.fit(
                X_tr,
                y_all[tr_idx],
                eval_set=[(X_va, y_all[va_idx])],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(300, verbose=False)],
            )
            va_bag += m.predict_proba(X_va)[:, 1] / args.n_seeds
            te_bag += m.predict_proba(X_te)[:, 1] / args.n_seeds
            all_iters.append(m.best_iteration_)

        oof_p[va_idx] = va_bag
        test_p_cv += te_bag / 5.0
        print(f"  [lgb_fe_{args.mode}_l{args.num_leaves} Fold {fold}] bag{args.n_seeds} AUC={roc_auc_score(y_all[va_idx], va_bag):.6f}", flush=True)

    # Full-data refit across n_seeds encoder seeds
    n_refit = int(round(np.mean(all_iters) * 1.25))
    all_idx = np.arange(len(train))
    test_p_refit = np.zeros(len(test), dtype=np.float64)
    for s in range(args.n_seeds):
        X_full, _, X_te_full = get_frames(all_idx, np.array([0]), SEED + 700 + s)
        m_full = lgb.LGBMClassifier(**{**base_params, "n_estimators": n_refit, "random_state": SEED + s})
        m_full.fit(X_full, y_all)
        test_p_refit += m_full.predict_proba(X_te_full)[:, 1] / args.n_seeds

    name = f"lgb_fe_{args.mode}_l{args.num_leaves}_bag{args.n_seeds}"
    np.save(OOF_DIR / f"{name}_test_cvavg.npy", test_p_cv)
    auc = save_oof(
        name,
        oof_p,
        test_p_refit,
        y_all,
        folds=folds,
        meta={"mode": args.mode, "num_leaves": args.num_leaves, "smooth": args.smooth, "n_seeds": args.n_seeds, "mean_iter": float(np.mean(all_iters)), "n_refit": n_refit, "elapsed_sec": time.time() - t0},
        oof_logits=probs_to_logits(oof_p),
        test_logits=probs_to_logits(test_p_refit),
    )

    if args.submit:
        sub_path = make_submission(f"sub02_{name}", test_p_refit, ref_sub_path=SUB_DIR / "sub01_lgb_raw_d2.csv")
        submit_to_kaggle(sub_path, f"Sub2: {name} | 5fold OOF={auc:.6f}")


if __name__ == "__main__":
    main()
