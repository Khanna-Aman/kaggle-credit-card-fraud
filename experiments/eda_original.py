"""Experiment: audit the original 20k-row dataset against the competition data (schema, value overlap, base rate).
"""
import glob
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import ORIG_DIR, TARGET, TEST_PATH, TRAIN_PATH


def audit_file(path: Path, tr: pd.DataFrame, te: pd.DataFrame):
    print(f"\n{'='*70}\nAUDITING: {path}\n{'='*70}")
    df = pd.read_csv(path)
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

    tr_cols = set(tr.columns) - {"id"}
    orig_cols = set(df.columns)
    common = sorted(tr_cols & orig_cols)
    only_tr = sorted(tr_cols - orig_cols)
    only_orig = sorted(orig_cols - tr_cols)
    print(f"Common cols ({len(common)}): {common}")
    print(f"Only in train ({len(only_tr)}): {only_tr}")
    print(f"Only in orig ({len(only_orig)}): {only_orig}")

    # Identify target column in orig
    tgt_candidates = [c for c in df.columns if "fraud" in c.lower() or "target" in c.lower()]
    print(f"Target candidates: {tgt_candidates}")
    if TARGET in df.columns:
        print(f"Orig {TARGET} rate: {df[TARGET].mean():.6f} (n_pos={df[TARGET].sum()}, total={len(df)})")

    feat_common = [c for c in common if c != TARGET]
    if feat_common:
        # Check exact row overlap
        tr_h = pd.util.hash_pandas_object(tr[feat_common], index=False)
        te_h = pd.util.hash_pandas_object(te[feat_common], index=False)
        or_h = set(pd.util.hash_pandas_object(df[feat_common], index=False))
        print(f"Exact row overlap (orig vs train): {tr_h.isin(or_h).sum()}")
        print(f"Exact row overlap (orig vs test):  {te_h.isin(or_h).sum()}")

        # Per-column value overlap and univariate orig-TE AUC on train
        if TARGET in df.columns:
            prior = df[TARGET].mean()
            print("\nColumn-by-column overlap & orig-TE AUC on train:")
            for c in feat_common:
                or_u = set(df[c].dropna().unique())
                ov_pct = tr[c].isin(or_u).mean() * 100
                stats = df.groupby(c)[TARGET].agg(["count", "mean"])
                smooth = (stats["count"] * stats["mean"] + 20 * prior) / (stats["count"] + 20)
                mapped = tr[c].map(smooth).fillna(prior)
                auc = roc_auc_score(tr[TARGET], mapped)
                print(
                    f"  {c:28s} | orig_nuniq={len(or_u):6d} | tr_in_orig={ov_pct:6.2f}% "
                    f"| orig_TE_AUC_on_tr={auc:.5f}"
                )


def main():
    tr = pd.read_csv(TRAIN_PATH)
    te = pd.read_csv(TEST_PATH)
    csvs = sorted(Path(p) for p in glob.glob(str(ORIG_DIR / "**" / "*.csv"), recursive=True))
    print(f"Found {len(csvs)} original CSV files: {csvs}")
    for p in csvs:
        audit_file(p, tr, te)


if __name__ == "__main__":
    main()
