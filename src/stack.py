"""Wide logistic stacker on logit-ranks, scored by fold-held-out CV on the shared seed-42 folds.

Run: python src/stack.py [--tag NAME] [--Cs 0.003,0.01,0.03] [--save C]
Members come from data/stack (build_library.py). Derived/stacked public files are excluded by name.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
ST = ROOT / "data" / "stack"
EXCLUDE = re.compile(r"stack|blend|veto|simplex|order_statistic|hybrid|ensemble|meta|sovereign|anchor|landmark|final|sub_", re.I)
FLAGS = ["is_new_merchant", "is_foreign_transaction", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
ZONE_CFG = [dict(v=4.0, cap=20.0, clean=False), dict(v=4.1, cap=33.0, clean=True), dict(v=5.5, cap=25.0, clean=True)]


def L(v):
    return logit((rankdata(v) - 0.5) / len(v)).astype(np.float32)


def zone_mask(fit, yfit, qry, g=0.99, frac=0.95):
    """Zero-fraud zones: thresholds from the fitting rows only (label-safe for held-out rows)."""
    def clean(f):
        return ((f.cvv_retry_count == 0) & (f.prior_disputes == 0) & ~f[FLAGS].astype(bool).any(axis=1)).to_numpy()
    fr, qr = fit.merchant_risk_score.to_numpy(), qry.merchant_risk_score.to_numpy()
    fv, qv = fit.velocity_score.to_numpy(), qry.velocity_score.to_numpy()
    fc, qc = clean(fit), clean(qry)
    m = qr < g * fr[yfit == 1].min()
    for z in ZONE_CFG:
        fg = (fv <= z["v"]) & (fc if z["clean"] else True)
        qg = (qv <= z["v"]) & (qc if z["clean"] else True)
        pos = fr[(yfit == 1) & fg]
        edge = min(z["cap"], frac * float(pos.min())) if len(pos) >= 10 else -np.inf
        m |= qg & (qr < edge)
    return m


def fit_predict(Xtr, ytr, Xte, C):
    m = LogisticRegression(C=C, max_iter=400, tol=1e-5)
    m.fit(Xtr, ytr)
    return m.decision_function(Xte), m.coef_[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="wide")
    ap.add_argument("--Cs", default="0.001,0.003,0.01,0.03")
    ap.add_argument("--save", type=float, default=None, help="C to refit on all rows and save test preds")
    ap.add_argument("--drop_packs", default="")
    ap.add_argument("--own_only", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    y = pd.read_csv(ROOT / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy()
    folds = np.load(ROOT / "data" / "folds_5.npy")
    mem = pd.read_csv(ST / "members.csv")
    keep = ~mem.key.str.contains(EXCLUDE) & ~mem.pack.str.contains("sovereign")
    for p in [s for s in a.drop_packs.split(",") if s]:
        keep &= ~mem.pack.str.contains(p)
    if a.own_only:
        keep &= mem.pack.eq("OWN")
    idx = np.where(keep.to_numpy())[0]
    O = np.load(ST / "oof.npy", mmap_mode="r")[:, idx]
    T = np.load(ST / "test.npy", mmap_mode="r")[:, idx]
    XO = np.stack([L(O[:, j]) for j in range(O.shape[1])], axis=1)
    XT = np.stack([L(T[:, j]) for j in range(T.shape[1])], axis=1)
    print(f"[{a.tag}] members={len(idx)} (of {len(mem)}) load+rank {time.time()-t0:.0f}s", flush=True)
    single = np.array([roc_auc_score(y, XO[:, j]) for j in range(XO.shape[1])])
    mean_auc = roc_auc_score(y, XO.mean(1))
    print(f"best single={single.max():.6f} ({mem.key[idx[single.argmax()]]})  plain mean={mean_auc:.6f}")

    Cs = [float(c) for c in a.Cs.split(",")]
    jobs = [(C, f) for C in Cs for f in range(5)]
    res = Parallel(n_jobs=min(len(jobs), 10))(
        delayed(fit_predict)(XO[folds != f], y[folds != f], XO[folds == f], C) for C, f in jobs)
    cols = ["cvv_retry_count", "prior_disputes", "merchant_risk_score", "velocity_score"] + FLAGS
    tr = pd.read_csv(ROOT / "playground-series-s6e11" / "train.csv", usecols=cols)
    out = {}
    for C in Cs:
        oof = np.zeros(len(y))
        for (c, f), (p, _) in zip(jobs, res, strict=True):
            if c == C:
                oof[folds == f] = p
        # zones, thresholds from the other folds
        oz = oof.copy()
        for f in range(5):
            mk = zone_mask(tr[folds != f], y[folds != f], tr[folds == f])
            oz[np.where(folds == f)[0][mk]] = oof.min() - 1.0
        fa = [roc_auc_score(y[folds == f], oof[folds == f]) for f in range(5)]
        fz = [roc_auc_score(y[folds == f], oz[folds == f]) for f in range(5)]
        out[C] = dict(auc=roc_auc_score(y, oof), fold_mean=float(np.mean(fa)), folds=fa,
                      auc_zone=roc_auc_score(y, oz), fold_mean_zone=float(np.mean(fz)), zone_up=int(sum(b > x for x, b in zip(fa, fz, strict=True))))
        print(f"C={C:<6} pooled={out[C]['auc']:.6f} foldmean={out[C]['fold_mean']:.6f} folds=[{', '.join(f'{x:.5f}' for x in fa)}] "
              f"| +zones pooled={out[C]['auc_zone']:.6f} foldmean={out[C]['fold_mean_zone']:.6f} up={out[C]['zone_up']}/5", flush=True)
        np.save(ST / f"stack_{a.tag}_C{C}_oof.npy", oof.astype(np.float32))
    if a.save is not None:
        C = a.save
        p, coef = fit_predict(XO, y, XT, C)
        te = pd.read_csv(ROOT / "playground-series-s6e11" / "test.csv", usecols=cols)
        mk = zone_mask(tr, y, te)
        pz = p.copy()
        pz[mk] = p.min() - 1.0
        np.save(ST / f"stack_{a.tag}_C{C}_test.npy", p.astype(np.float32))
        np.save(ST / f"stack_{a.tag}_C{C}_test_zone.npy", pz.astype(np.float32))
        w = pd.DataFrame(dict(pack=mem.pack[idx].values, key=mem.key[idx].values, single_auc=single, coef=coef)).sort_values("coef", ascending=False)
        w.to_csv(ST / f"stack_{a.tag}_C{C}_weights.csv", index=False)
        print(f"saved test preds; zone rows in test={int(mk.sum())}; top weights:")
        print(w.head(12).to_string(index=False))
        print("neg-weight members:", int((coef < 0).sum()), "of", len(coef))
    json.dump({str(k): v for k, v in out.items()}, open(ST / f"stack_{a.tag}_cv.json", "w"), indent=1)
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
