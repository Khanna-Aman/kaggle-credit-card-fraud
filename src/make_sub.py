"""Write a Kaggle submission from a saved test-score vector.

Scores are rank-normalised to (0, 1); ROC-AUC depends only on their order.

Usage: python src/make_sub.py <test_scores.npy> <name> [--ref submissions/earlier.csv]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parent.parent
N_TEST = 299984


def rank_normalise(p):
    p = np.asarray(p, dtype=np.float64)
    return (rankdata(p) - 0.5) / len(p)


def main():
    ap = argparse.ArgumentParser(description="Write a rank-normalised Kaggle submission.")
    ap.add_argument("scores", type=Path, help=".npy file with one score per test row")
    ap.add_argument("name", help="output file name, without .csv")
    ap.add_argument("--ref", type=Path, help="earlier submission; the new one must rank-correlate with it above 0.9")
    a = ap.parse_args()

    p = np.load(a.scores, allow_pickle=False).astype(np.float64)
    s = pd.read_csv(ROOT / "playground-series-s6e11" / "sample_submission.csv")
    assert len(p) == len(s) == N_TEST and np.isfinite(p).all() and np.std(p) > 0
    note = ""
    if a.ref is not None:
        ref = pd.read_csv(a.ref)
        assert (ref.id.values == s.id.values).all()
        c = spearmanr(ref.is_fraud.values, p).statistic
        assert c > 0.9, c
        note = f" spearman_vs_{a.ref.stem}={c:.4f}"
    s["is_fraud"] = rank_normalise(p)
    out = ROOT / "submissions" / f"{a.name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(out, index=False)
    print(f"wrote {out.name} rows={len(s)}{note}")


if __name__ == "__main__":
    main()
