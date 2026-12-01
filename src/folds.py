"""Create the frozen StratifiedKFold splits (5 and 10 folds, seed 42) used by every model and by the stacker.

Run once: python src/folds.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from config import FOLDS_5_PATH, FOLDS_10_PATH, SEED, TARGET, TRAIN_PATH


def create_frozen_folds():
    df = pd.read_csv(TRAIN_PATH, usecols=[TARGET])
    y = df[TARGET].astype(int).values

    for n_splits, out_path in [(5, FOLDS_5_PATH), (10, FOLDS_10_PATH)]:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        folds = np.full(len(y), -1, dtype=np.int8)
        for fold, (_, val_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
            folds[val_idx] = fold
        assert (folds >= 0).all()
        np.save(out_path, folds)
        counts = np.bincount(folds)
        pos_rates = [y[folds == f].mean() for f in range(n_splits)]
        print(
            f"Saved {out_path.name}: shape={folds.shape}, counts={counts.tolist()}, "
            f"pos_rate_range=[{min(pos_rates):.6f}, {max(pos_rates):.6f}]"
        )


if __name__ == "__main__":
    create_frozen_folds()
