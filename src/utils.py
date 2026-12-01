"""Shared helpers: data loading, frozen folds, logit/probability conversion, checked OOF saving, submission writing.
"""
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from config import (
    COMPETITION,
    FOLDS_5_PATH,
    FOLDS_10_PATH,
    ID_COL,
    OOF_DIR,
    SAMPLE_SUB_PATH,
    SUB_DIR,
    TARGET,
    TEST_PATH,
    TRAIN_PATH,
)


def load_data():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    return train, test


def load_folds(n_splits: int = 5) -> np.ndarray:
    path = FOLDS_5_PATH if n_splits == 5 else FOLDS_10_PATH
    return np.load(path)


def clip_probs(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def probs_to_logits(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    return logit(clip_probs(p, eps))


def logits_to_probs(z: np.ndarray) -> np.ndarray:
    return expit(np.asarray(z, dtype=np.float64))


def save_oof(
    name: str,
    oof_preds: np.ndarray,
    test_preds: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray | None = None,
    meta: dict[str, Any] | None = None,
    oof_logits: np.ndarray | None = None,
    test_logits: np.ndarray | None = None,
) -> float:
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    oof_preds = np.asarray(oof_preds, dtype=np.float64)
    test_preds = np.asarray(test_preds, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int32)

    assert oof_preds.shape == y_true.shape, f"OOF shape mismatch: {oof_preds.shape} vs {y_true.shape}"
    assert np.isfinite(oof_preds).all(), f"{name}: NaN/Inf in oof_preds"
    assert np.isfinite(test_preds).all(), f"{name}: NaN/Inf in test_preds"

    overall_auc = float(roc_auc_score(y_true, oof_preds))
    fold_aucs = []
    if folds is not None:
        for f in sorted(np.unique(folds)):
            mask = folds == f
            fold_aucs.append(float(roc_auc_score(y_true[mask], oof_preds[mask])))

    np.save(OOF_DIR / f"{name}_oof.npy", oof_preds)
    np.save(OOF_DIR / f"{name}_test.npy", test_preds)

    if oof_logits is not None and test_logits is not None:
        assert np.isfinite(oof_logits).all() and np.isfinite(test_logits).all()
        np.save(OOF_DIR / f"{name}_oof_logit.npy", np.asarray(oof_logits, dtype=np.float64))
        np.save(OOF_DIR / f"{name}_test_logit.npy", np.asarray(test_logits, dtype=np.float64))

    z_oof = oof_logits if oof_logits is not None else probs_to_logits(oof_preds)
    info = {
        "name": name,
        "overall_oof_auc": overall_auc,
        "fold_aucs": fold_aucs,
        "fold_mean_auc": float(np.mean(fold_aucs)) if fold_aucs else overall_auc,
        "fold_std_auc": float(np.std(fold_aucs)) if fold_aucs else 0.0,
        "oof_mean_prob": float(np.mean(oof_preds)),
        "test_mean_prob": float(np.mean(test_preds)),
        "logit_mean": float(np.mean(z_oof)),
        "logit_std": float(np.std(z_oof)),
        "meta": meta or {},
    }
    with open(OOF_DIR / f"{name}_meta.json", "w") as f:
        json.dump(info, f, indent=2)

    folds_str = ", ".join(f"{a:.6f}" for a in fold_aucs)
    print(
        f"[{name}] OOF AUC = {overall_auc:.6f} | folds=[{folds_str}] "
        f"| mean_p(oof/test)={info['oof_mean_prob']:.5f}/{info['test_mean_prob']:.5f} "
        f"| logit_std={info['logit_std']:.3f}"
    )
    return overall_auc


def make_submission(
    name: str,
    test_preds: np.ndarray,
    ref_sub_path: Path | None = None,
) -> Path:
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(SAMPLE_SUB_PATH)
    test_preds = np.asarray(test_preds, dtype=np.float64)

    assert len(test_preds) == len(sample), f"Row mismatch: {len(test_preds)} vs {len(sample)}"
    assert np.isfinite(test_preds).all(), "NaN or Inf found in test_preds"
    assert np.std(test_preds) > 1e-8, "Zero variance in test_preds"
    assert (test_preds >= 0.0).all() and (test_preds <= 1.0).all(), (
        f"Predictions out of [0,1]: min={test_preds.min()}, max={test_preds.max()}"
    )

    if ref_sub_path is not None and Path(ref_sub_path).exists():
        ref = pd.read_csv(ref_sub_path)
        corr = spearmanr(ref[TARGET].values, test_preds).statistic
        print(f"[verify] Spearman rank corr vs {Path(ref_sub_path).name}: {corr:.6f}")
        assert corr > 0.90, f"Rank correlation too low ({corr:.4f})! Check ID alignment / pipeline."

    sub = pd.DataFrame({ID_COL: sample[ID_COL].values, TARGET: test_preds})
    assert (sub[ID_COL].values == sample[ID_COL].values).all(), "ID column mismatch!"

    out_path = SUB_DIR / f"{name}.csv"
    sub.to_csv(out_path, index=False)
    print(f"[submission] Saved verified submission to {out_path} ({len(sub)} rows)")
    return out_path


def submit_to_kaggle(path: Path, message: str, wait_sec: int = 35) -> str:
    cmd = [
        "kaggle",
        "competitions",
        "submit",
        "-c",
        COMPETITION,
        "-f",
        str(path),
        "-m",
        message,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    print(res.stdout.strip())
    if res.returncode != 0:
        raise RuntimeError(f"Kaggle submit failed: {res.stderr}")

    print(f"Waiting {wait_sec}s for Kaggle scoring...")
    time.sleep(wait_sec)
    check = subprocess.run(
        ["kaggle", "competitions", "submissions", "-c", COMPETITION],
        capture_output=True,
        text=True,
    )
    print(check.stdout.strip())
    return check.stdout.strip()
