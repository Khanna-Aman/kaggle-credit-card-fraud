"""Build one checked member library from public OOF/test packs + our own OOFs.

Untrusted inputs: only arrays/tables are loaded (np.load allow_pickle=False, read_csv, read_parquet).
Output: data/stack/{oof.npy,test.npy} (float32 raw scores, columns = members), members.csv (inventory + checks).
Run: python src/build_library.py
"""
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
PUB = ROOT / "data" / "public_oof"
OUT = ROOT / "data" / "stack"
OUT.mkdir(parents=True, exist_ok=True)
NTR, NTE = 699960, 299984

y = pd.read_csv(ROOT / "playground-series-s6e11" / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy().astype(np.int8)
folds = np.load(ROOT / "data" / "folds_5.npy")
assert len(y) == NTR and len(folds) == NTR

SKIP_NAME = re.compile(r"(^|[_\W])(id|ids|fold|folds|fold_ids|y_train|index)($|[_\W])", re.I)


def arrays_from_file(p: Path):
    """Yield (name, 1-D float array) for every numeric column of length NTR or NTE in a file."""
    suf = p.suffix.lower()
    try:
        if suf == ".npy":
            a = np.load(p, allow_pickle=False)
            yield from split_array(p.stem, a)
        elif suf == ".npz":
            z = np.load(p, allow_pickle=False)
            names = None
            for k in z.files:
                a = z[k]
                if a.dtype.kind in "US" and a.ndim == 1:
                    names = (k, [str(s) for s in a])
            for k in z.files:
                a = z[k]
                if a.dtype.kind in "fiub":
                    yield from split_array(f"{p.stem}:{k}", a, names)
        elif suf in (".csv", ".parquet"):
            if suf == ".csv":
                with open(p) as fh:
                    n = sum(1 for _ in fh) - 1
                if n not in (NTR, NTE):
                    return
                df = pd.read_csv(p)
            else:
                df = pd.read_parquet(p)
                if len(df) not in (NTR, NTE):
                    return
            for c in df.columns:
                if df[c].dtype.kind in "fiub":
                    yield f"{p.stem}:{c}", df[c].to_numpy()
    except Exception as e:  # noqa
        print(f"  [warn] {p.name}: {type(e).__name__} {str(e)[:80]}", file=sys.stderr)


def split_array(name, a, names=None):
    if a.dtype.kind not in "fiub":
        return
    if a.ndim == 1 and len(a) in (NTR, NTE):
        yield name, a
    elif a.ndim == 2:
        if a.shape[0] in (NTR, NTE) and a.shape[1] <= 400:
            for j in range(a.shape[1]):
                tag = names[1][j] if names and len(names[1]) == a.shape[1] else f"c{j}"
                yield f"{name}:{tag}", a[:, j]
        elif a.shape[1] in (NTR, NTE) and a.shape[0] <= 400:
            for j in range(a.shape[0]):
                tag = names[1][j] if names and len(names[1]) == a.shape[0] else f"c{j}"
                yield f"{name}:{tag}", a[j]


def norm_key(name: str) -> str:
    s = name.lower()
    s = re.sub(r"(out_of_fold|oof|test|train|preds?|predictions?|pair|sub(mission)?)", " ", s)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def side(name: str, n: int) -> str:
    return "oof" if n == NTR else "test"


rows, oofs, tests = [], [], []
ref_oof = np.load(ROOT / "oof" / "lgb_fe_lean_l3_bag3_oof.npy")
ref_te = np.load(ROOT / "oof" / "lgb_fe_lean_l3_bag3_test.npy")
ref_oof_r, ref_te_r = rankdata(ref_oof), rankdata(ref_te)
sub_o = np.random.RandomState(0).choice(NTR, 100000, replace=False)
sub_t = np.random.RandomState(1).choice(NTE, 100000, replace=False)


def spear(a, b_rank, idx):
    return float(np.corrcoef(rankdata(a[idx]), rankdata(b_rank[idx]))[0, 1])


def add_member(pack, key, o, t):
    o = np.asarray(o, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    info = dict(pack=pack, key=key, ok=False, why="")
    if not (np.isfinite(o).all() and np.isfinite(t).all()):
        info["why"] = "nonfinite"
        rows.append(info)
        return
    if np.unique(o[:5000]).size < 50 and np.unique(o).size < 1000:
        info["why"] = "few_unique"
        rows.append(info)
        return
    auc = roc_auc_score(y, o)
    if auc < 0.5:
        info["why"] = f"auc<0.5 ({auc:.4f})"
        rows.append(info)
        return
    fa = [roc_auc_score(y[folds == f], o[folds == f]) for f in range(5)]
    co, ct = spear(o, ref_oof_r, sub_o), spear(t, ref_te_r, sub_t)
    info.update(auc=auc, fmin=min(fa), fmax=max(fa), corr_oof=co, corr_te=ct, corr_gap=abs(co - ct),
                uniq_oof=int(np.unique(o).size), uniq_te=int(np.unique(t).size))
    if auc < 0.930:
        info["why"] = "weak"
    elif auc > 0.9521:
        info["why"] = "too_high(stack_or_leak)"
    elif min(fa) < 0.93:
        info["why"] = "bad_fold"
    elif abs(co - ct) > 0.03:
        info["why"] = "oof_test_mismatch"
    else:
        info["ok"] = True
        oofs.append(o.astype(np.float32))
        tests.append(t.astype(np.float32))
    rows.append(info)


# our own members first
for name in ["lgb_fe_lean_l3_bag3", "lgb_raw_d2"]:
    add_member("OWN", name, np.load(ROOT / "oof" / f"{name}_oof.npy"), np.load(ROOT / "oof" / f"{name}_test.npy"))
for p in sorted((ROOT / "oof").glob("*_oof.npy")):
    name = p.name[:-8]
    if name not in ("lgb_fe_lean_l3_bag3", "lgb_raw_d2") and (ROOT / "oof" / f"{name}_test.npy").exists():
        add_member("OWN", name, np.load(p), np.load(ROOT / "oof" / f"{name}_test.npy"))

for pack_dir in sorted(list(PUB.iterdir()) + list((ROOT / "data" / "public_kernels").iterdir())):
    if not pack_dir.is_dir():
        continue
    pack = pack_dir.name.split("__")[0] + "/" + pack_dir.name.split("__")[1][:28]
    cand = {"oof": {}, "test": {}}
    for p in sorted(pack_dir.rglob("*")):
        if p.suffix.lower() not in (".npy", ".npz", ".csv", ".parquet"):
            continue
        rel = str(p.relative_to(pack_dir).with_suffix(""))
        for name, a in arrays_from_file(p):
            col = name.split(":", 1)[1] if ":" in name else ""
            if SKIP_NAME.search(col) or SKIP_NAME.search(p.stem) and not col:
                continue
            full = rel + (":" + col if col else "")
            k = norm_key(full)
            cand[side(full, len(a))].setdefault(k, (full, a))
    paired = sorted(set(cand["oof"]) & set(cand["test"]))
    n0 = len(oofs)
    for k in paired:
        add_member(pack, cand["oof"][k][0], cand["oof"][k][1], cand["test"][k][1])
    print(f"{pack:55s} oof={len(cand['oof']):4d} test={len(cand['test']):4d} paired={len(paired):4d} kept={len(oofs)-n0:4d}", flush=True)
    for k in sorted(set(cand["oof"]) - set(paired))[:400]:
        rows.append(dict(pack=pack, key=cand["oof"][k][0], ok=False, why="no_test_pair"))

inv = pd.DataFrame(rows)
kept = inv[inv.ok].reset_index(drop=True)
O = np.stack(oofs, axis=1)
T = np.stack(tests, axis=1)

# drop exact / near duplicates (rank corr > 0.99995 on a subsample of OOF)
R = np.stack([rankdata(O[sub_o, j]) for j in range(O.shape[1])], axis=1).astype(np.float32)
R = (R - R.mean(0)) / R.std(0)
keep = []
order = np.argsort(-kept["auc"].to_numpy())
for j in order:
    if keep:
        c = (R[:, keep].T @ R[:, j]) / len(sub_o)
        if c.max() > 0.99995:
            kept.loc[j, "why"] = f"dup_of:{kept.loc[keep[int(c.argmax())], 'key']}"
            continue
    keep.append(j)
keep = sorted(keep)
kept["in_library"] = False
kept.loc[keep, "in_library"] = True
np.save(OUT / "oof.npy", O[:, keep])
np.save(OUT / "test.npy", T[:, keep])
lib = kept.loc[keep].reset_index(drop=True)
lib.to_csv(OUT / "members.csv", index=False)
inv.to_csv(OUT / "inventory_all.csv", index=False)
print(f"\ncandidates={len(inv)} passed_checks={len(kept)} after_dedup={len(lib)}")
print(inv[~inv.ok].why.str.replace(r"\(.*", "", regex=True).value_counts().to_string())
pd.set_option("display.width", 200)
print(lib.sort_values("auc", ascending=False)[["pack", "key", "auc", "corr_oof", "corr_gap"]].head(25).to_string(index=False))
print("packs in library:\n", lib.pack.value_counts().to_string())
