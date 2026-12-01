"""RealMLP and TabM via pytabkit (realmlp_v1 0.94919, tabm_v1 0.94946). RealMLP failed the library's OOF-vs-test check.

Run: python src/train_pytabkit.py --model {realmlp,tabm,both}
"""
import argparse
import time

import numpy as np
import torch
from pytabkit import RealMLP_TD_Classifier, TabM_D_Classifier
from sklearn.metrics import roc_auc_score

from config import CAT_COLS, SEED, TARGET
from features import build_static_features
from lean_ablate import assemble_lean
from utils import load_data, load_folds, probs_to_logits, save_oof


def run_pytabkit_model(model_kind: str, device_str: str, bundle, y_all, folds, fold_only: int = -1):
    t0 = time.time()
    oof_p = np.zeros(len(y_all), dtype=np.float64)
    test_p = np.zeros(len(bundle["raw_te"]), dtype=np.float64)

    fold_list = [fold_only] if fold_only >= 0 else list(range(5))
    for fold in fold_list:
        f_t0 = time.time()
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        X_tr, X_va, X_te = assemble_lean(bundle, tr_idx, va_idx, y_all, include_bpe=True, smooth=20.0, te_seed=SEED + fold)

        # Ensure clean dtypes for pytabkit
        for df in (X_tr, X_va, X_te):
            for c in CAT_COLS:
                df[c] = df[c].astype(str).astype("category")

        if model_kind == "realmlp":
            clf = RealMLP_TD_Classifier(
                device=device_str,
                random_state=SEED + fold,
                n_cv=1,
                n_epochs=64,
                batch_size=1024,
                val_metric_name="1-auc_ovr",
                verbosity=1,
            )
        elif model_kind == "tabm":
            clf = TabM_D_Classifier(
                device=device_str,
                random_state=SEED + fold,
                n_cv=1,
                n_epochs=64,
                patience=12,
                batch_size=1024,
                val_metric_name="1-auc_ovr",
                verbosity=1,
            )
        else:
            raise ValueError(model_kind)

        # pytabkit splits val_fraction internally if X_val isn't passed; check if X_val/y_val supported
        try:
            clf.fit(X_tr, y_all[tr_idx], X_val=X_va, y_val=y_all[va_idx], cat_col_names=CAT_COLS)
        except TypeError:
            clf.fit(X_tr, y_all[tr_idx], val_idxs=None)

        p_va = clf.predict_proba(X_va)[:, 1]
        p_te = clf.predict_proba(X_te)[:, 1]
        auc = roc_auc_score(y_all[va_idx], p_va)
        print(f"  [{model_kind} Fold {fold}] AUC={auc:.6f} | time={time.time()-f_t0:.1f}s", flush=True)
        if fold_only >= 0:
            return
        oof_p[va_idx] = p_va
        test_p += p_te / 5.0

    name = f"{model_kind}_v1"
    save_oof(
        name,
        oof_p,
        test_p,
        y_all,
        folds=folds,
        meta={"device": device_str, "elapsed_sec": time.time() - t0},
        oof_logits=probs_to_logits(oof_p),
        test_logits=probs_to_logits(test_p),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["realmlp", "tabm", "both"], default="both")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--fold", type=int, default=-1)
    args = parser.parse_args()

    train, test = load_data()
    folds = load_folds(5)
    y_all = train[TARGET].astype(np.int32).to_numpy()
    bundle = build_static_features(train, test, force=False)

    models = ["realmlp", "tabm"] if args.model == "both" else [args.model]
    for m in models:
        try:
            run_pytabkit_model(m, args.device, bundle, y_all, folds, fold_only=args.fold)
        except Exception as e:
            if args.device != "cpu":
                print(f"[{m}] {args.device} failed ({e}); retrying on cpu...", flush=True)
                run_pytabkit_model(m, "cpu", bundle, y_all, folds, fold_only=args.fold)
            else:
                raise


if __name__ == "__main__":
    main()
