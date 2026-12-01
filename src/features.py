"""Feature engineering, built once and cached in data/cache/.

Group A: exact-value frequencies, percentile ranks, rounding keys.
Group B: truncated-digit keys and GPT-2 BPE value tokens (the synthetic data keeps traces of how numbers were written).
Group C: domain ratios, flag bitmasks, group aggregates, pairwise keys.
Group D: lookups into the original 20k-row dataset.
Target encodings are nested inside each training fold, so no row sees its own label.
"""
import time
from collections.abc import Sequence
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import tiktoken
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold

from config import (
    ALL_FEATURES,
    BOOL_COLS,
    CACHE_DIR,
    CAT_COLS,
    FLOAT_COLS,
    NUM_COLS,
    ORIG_DIR,
    SEED,
    TARGET,
)

ORIG_CSV = ORIG_DIR / "uditjain2026" / "credit_card_fraud_2026.csv"


def _clip_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1.0 - eps)
    return logit(p).astype(np.float32)


def _factorize_pair(s_tr: np.ndarray, s_va: np.ndarray, s_te: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Map values to integer IDs based on combined unique values (no target info used)."""
    n_tr, n_va = len(s_tr), len(s_va)
    combined = pd.Series(np.concatenate([s_tr, s_va, s_te]))
    codes, uniques = pd.factorize(combined, sort=False)
    codes = codes.astype(np.int32)
    return codes[:n_tr], codes[n_tr : n_tr + n_va], codes[n_tr + n_va :], len(uniques)


def compute_nested_te_block(
    key_df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    key_df_va: pd.DataFrame,
    key_df_te: pd.DataFrame,
    smooths: Sequence[float] = (5.0, 25.0),
    inner_splits: int = 5,
    seed: int = SEED,
    prefix: str = "te",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Strictly leak-free nested OOF Bayesian-smoothed Log-Odds Target Encoding.
    Uses pure numpy bincount for speed (~50x faster than pandas groupby).
    """
    n_tr = len(key_df_tr)
    skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    inner_folds = list(skf.split(np.zeros(n_tr), y_tr))
    prior = float(y_tr.mean())
    y_f64 = y_tr.astype(np.float64)

    out_tr: dict[str, np.ndarray] = {}
    out_va: dict[str, np.ndarray] = {}
    out_te: dict[str, np.ndarray] = {}

    for col in key_df_tr.columns:
        c_tr, c_va, c_te, k_card = _factorize_pair(
            key_df_tr[col].to_numpy(),
            key_df_va[col].to_numpy(),
            key_df_te[col].to_numpy(),
        )
        # Handle any -1 (NaN) safely by shifting by +1
        has_na = (c_tr < 0).any() or (c_va < 0).any() or (c_te < 0).any()
        if has_na:
            c_tr = c_tr + 1
            c_va = c_va + 1
            c_te = c_te + 1
            k_card += 1

        # Precompute full outer train stats for va and te
        full_cnt = np.bincount(c_tr, minlength=k_card).astype(np.float64)
        full_pos = np.bincount(c_tr, weights=y_f64, minlength=k_card).astype(np.float64)

        # Precompute inner-fold stats
        in_cnts = []
        in_poss = []
        in_priors = []
        for itr, _iva in inner_folds:
            in_cnts.append(np.bincount(c_tr[itr], minlength=k_card).astype(np.float64))
            in_poss.append(np.bincount(c_tr[itr], weights=y_f64[itr], minlength=k_card).astype(np.float64))
            in_priors.append(float(y_f64[itr].mean()))

        for m in smooths:
            m_tag = f"{int(m)}" if float(m).is_integer() else f"{m}"
            feat_name = f"{prefix}_m{m_tag}_{col}"

            tr_arr = np.empty(n_tr, dtype=np.float32)
            for idx_f, (_, iva) in enumerate(inner_folds):
                cnt = in_cnts[idx_f]
                pos = in_poss[idx_f]
                pr = in_priors[idx_f]
                rate = (pos + m * pr) / (cnt + m)
                tr_arr[iva] = _clip_logit(rate[c_tr[iva]])

            full_rate = (full_pos + m * prior) / (full_cnt + m)
            out_tr[feat_name] = tr_arr
            out_va[feat_name] = _clip_logit(full_rate[c_va])
            out_te[feat_name] = _clip_logit(full_rate[c_te])

    return (
        pd.DataFrame(out_tr, index=key_df_tr.index),
        pd.DataFrame(out_va, index=key_df_va.index),
        pd.DataFrame(out_te, index=key_df_te.index),
    )


def _encode_bpe_col(series_str: pd.Series, enc) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode a string series using GPT-2 BPE via unique-value cache."""
    uniques = series_str.unique()
    t0_map, t1_map, tl_map, n_map = {}, {}, {}, {}
    for s in uniques:
        toks = enc.encode(str(s))
        n = len(toks)
        t0_map[s] = toks[0] if n >= 1 else -1
        t1_map[s] = toks[1] if n >= 2 else -1
        tl_map[s] = toks[-1] if n >= 1 else -1
        n_map[s] = n
    return (
        series_str.map(t0_map).to_numpy(dtype=np.int32),
        series_str.map(t1_map).to_numpy(dtype=np.int32),
        series_str.map(tl_map).to_numpy(dtype=np.int32),
        series_str.map(n_map).to_numpy(dtype=np.int8),
    )


def build_static_features(train: pd.DataFrame, test: pd.DataFrame, force: bool = False) -> dict[str, pd.DataFrame]:
    """
    Build and cache all label-free static features & key columns (split into train/test),
    organized by Feature Groups A, B, C, D.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "static_fe_v1.pkl"
    if cache_path.exists() and not force:
        return pd.read_pickle(cache_path)

    t0 = time.time()
    print("[features] Building static features (Groups A, B, C, D)...")
    n_tr = len(train)
    full = pd.concat([train[ALL_FEATURES], test[ALL_FEATURES]], ignore_index=True)

    # Read raw string columns for exact BPE tokenization
    tr_str = pd.read_csv(
        Path(__file__).resolve().parent.parent / "playground-series-s6e11" / "train.csv",
        usecols=FLOAT_COLS,
        dtype=str,
    )
    te_str = pd.read_csv(
        Path(__file__).resolve().parent.parent / "playground-series-s6e11" / "test.csv",
        usecols=FLOAT_COLS,
        dtype=str,
    )
    full_str = pd.concat([tr_str, te_str], ignore_index=True)

    # 1. Raw base features
    raw_df = full.copy()
    for c in BOOL_COLS:
        raw_df[c] = raw_df[c].astype(np.int8)
    for c in CAT_COLS:
        raw_df[c] = raw_df[c].astype("category")

    # 2. Group A: Exact-value frequency, percentile rank, and multi-scale rounding keys
    grp_a_num = {}
    grp_a_keys = {}
    for c in ALL_FEATURES:
        vals = full[c].astype(str) if c in CAT_COLS else full[c]
        vc = vals.value_counts(dropna=False)
        freq = vals.map(vc).to_numpy(dtype=np.float32)
        grp_a_num[f"freq_{c}"] = freq
        grp_a_num[f"log_freq_{c}"] = np.log1p(freq).astype(np.float32)
        if c in NUM_COLS:
            grp_a_num[f"pct_{c}"] = (full[c].rank(pct=True)).to_numpy(dtype=np.float32)
        grp_a_keys[c] = full[c].astype(str).to_numpy() if c in CAT_COLS else full[c].to_numpy()

    for c in ["amount_usd", "account_balance_usd", "distance_from_home_km", "hours_since_last_txn"]:
        x = full[c].to_numpy(dtype=np.float64)
        grp_a_keys[f"r1_{c}"] = np.round(x, 1)
        grp_a_keys[f"rm1_{c}"] = np.round(x, -1)

    # 3. Group B: Digit, Decimal, Truncated Keys & GPT-2 BPE Token Forensics
    enc = tiktoken.get_encoding("gpt2")
    grp_b_num = {}
    grp_b_keys = {}
    for c in FLOAT_COLS:
        x = full[c].to_numpy(dtype=np.float64)
        i_part = np.floor(x + 1e-9).astype(np.int64)
        s_int = pd.Series(i_part.astype(str))
        s_raw = full_str[c]

        grp_b_num[f"is_int_{c}"] = (np.abs(x - np.round(x)) < 1e-6).astype(np.int8)
        grp_b_num[f"tenths_{c}"] = (np.floor(x * 10 + 1e-6).astype(np.int64) % 10).astype(np.int8)
        grp_b_num[f"cents_{c}"] = (np.round(x * 100).astype(np.int64) % 100).astype(np.int8)
        grp_b_num[f"int_mod10_{c}"] = (i_part % 10).astype(np.int8)
        grp_b_num[f"int_mod5_{c}"] = (i_part % 5).astype(np.int8)
        grp_b_num[f"lead1_{c}"] = s_int.str[0].astype(np.int8).to_numpy()
        grp_b_num[f"strlen_{c}"] = s_raw.str.len().to_numpy(dtype=np.int8)

        # Truncated digit keys for TE (strictly no rounding!)
        grp_b_keys[f"cents_{c}"] = grp_b_num[f"cents_{c}"]
        grp_b_keys[f"key_int_{c}"] = i_part
        grp_b_keys[f"key_ten_{c}"] = np.floor(x / 10.0 + 1e-9).astype(np.int64)
        grp_b_keys[f"key_dec_{c}"] = np.floor(x * 10.0 + 1e-6).astype(np.int64)
        grp_b_keys[f"key_l1_{c}"] = (s_int.str.len() * 10 + s_int.str[0].astype(int)).to_numpy(dtype=np.int32)
        grp_b_keys[f"key_l2_{c}"] = (s_int.str.len() * 100 + s_int.str[:2].astype(int)).to_numpy(dtype=np.int32)

        # GPT-2 BPE tokens
        t0_arr, t1_arr, tl_arr, nt_arr = _encode_bpe_col(s_raw, enc)
        grp_b_num[f"bpe_ntok_{c}"] = nt_arr
        for tag, arr in [("t0", t0_arr), ("t1", t1_arr), ("tl", tl_arr)]:
            vc_t = pd.Series(arr).value_counts()
            grp_b_num[f"bpe_freq_{tag}_{c}"] = pd.Series(arr).map(vc_t).to_numpy(dtype=np.float32)
            grp_b_keys[f"bpe_{tag}_{c}"] = arr

    # 4. Group C: Domain Physics, Bitmasks, Group Aggs & Pairwise Interaction Keys
    grp_c_num = {}
    grp_c_keys = {}

    amt = full["amount_usd"].to_numpy(dtype=np.float64)
    bal = full["account_balance_usd"].to_numpy(dtype=np.float64)
    hrs = full["hours_since_last_txn"].to_numpy(dtype=np.float64)
    dist = full["distance_from_home_km"].to_numpy(dtype=np.float64)
    tx24 = full["txn_count_last_24h"].to_numpy(dtype=np.float64)
    vel = full["velocity_score"].to_numpy(dtype=np.float64)
    mrs = full["merchant_risk_score"].to_numpy(dtype=np.float64)

    grp_c_num["log1p_amount"] = np.log1p(amt).astype(np.float32)
    grp_c_num["log1p_balance"] = np.log1p(bal).astype(np.float32)
    grp_c_num["amt_bal_ratio"] = (amt / (bal + 1.0)).astype(np.float32)
    grp_c_num["bal_minus_amt"] = (bal - amt).astype(np.float32)
    grp_c_num["dist_per_hour"] = (dist / (hrs + 0.05)).astype(np.float32)
    grp_c_num["txns_per_hour"] = (tx24 / (hrs + 0.05)).astype(np.float32)
    grp_c_num["amt_x_mrs"] = (np.log1p(amt) * mrs).astype(np.float32)
    grp_c_num["vel_x_mrs"] = (vel * mrs).astype(np.float32)
    grp_c_num["cvv_x_mrs"] = (full["cvv_retry_count"].to_numpy(dtype=np.float32) * mrs).astype(np.float32)

    # Linear residual of velocity_score explained by (txn_count_last_24h, hours_since_last_txn)
    A_vel = np.column_stack([np.ones(len(full)), tx24, np.log1p(hrs)])
    coef_vel, _, _, _ = np.linalg.lstsq(A_vel, vel, rcond=None)
    grp_c_num["vel_residual"] = (vel - A_vel @ coef_vel).astype(np.float32)

    # Boolean bitmask (0..63) + sum + clean zone flag
    mask = np.zeros(len(full), dtype=np.int32)
    fsum = np.zeros(len(full), dtype=np.int8)
    for idx_b, bc in enumerate(BOOL_COLS):
        bv = full[bc].to_numpy(dtype=np.int32)
        mask += (bv << idx_b)
        fsum += bv.astype(np.int8)
    grp_c_num["flags_mask"] = mask
    grp_c_num["flags_sum"] = fsum
    grp_c_num["is_clean_flags"] = (
        (full["cvv_retry_count"].to_numpy() == 0)
        & (full["prior_disputes"].to_numpy() == 0)
        & (fsum == 0)
    ).astype(np.int8)
    grp_c_keys["flags_mask"] = mask

    # Group aggregations (mean, std, zscore)
    for gcol in ["merchant_category", "auth_method", "channel", "device_type", "card_type", "customer_age"]:
        g_s = full[gcol].astype(str)
        for vcol in ["amount_usd", "merchant_risk_score", "velocity_score", "hours_since_last_txn"]:
            grp = full.groupby(g_s, observed=False)[vcol]
            gmean = grp.transform("mean").to_numpy(dtype=np.float32)
            gstd = grp.transform("std").fillna(1.0).to_numpy(dtype=np.float32) + 1e-5
            grp_c_num[f"gmean_{gcol}_{vcol}"] = gmean
            grp_c_num[f"gz_{gcol}_{vcol}"] = ((full[vcol].to_numpy(dtype=np.float32) - gmean) / gstd).astype(np.float32)

    # High-signal interaction keys (hashed strings -> int64)
    mrs_q = pd.qcut(mrs, q=20, labels=False, duplicates="drop").astype(np.int32)
    vel_q = pd.qcut(vel, q=20, labels=False, duplicates="drop").astype(np.int32)
    age_s = full["customer_age"].to_numpy(dtype=np.int32)
    cvv_s = full["cvv_retry_count"].to_numpy(dtype=np.int32)
    tx_s = full["txn_count_last_24h"].to_numpy(dtype=np.int32)
    disp_s = full["prior_disputes"].to_numpy(dtype=np.int32)
    cat_codes = {c: pd.factorize(full[c].astype(str))[0].astype(np.int32) for c in CAT_COLS}

    inter_defs = {
        "auth_x_mcat": (cat_codes["auth_method"], cat_codes["merchant_category"]),
        "auth_x_newm": (cat_codes["auth_method"], full["is_new_merchant"].to_numpy(dtype=np.int32)),
        "mcat_x_newm": (cat_codes["merchant_category"], full["is_new_merchant"].to_numpy(dtype=np.int32)),
        "auth_x_cvv": (cat_codes["auth_method"], cvv_s),
        "mcat_x_cvv": (cat_codes["merchant_category"], cvv_s),
        "cvv_x_flags": (cvv_s, mask),
        "newm_x_flags": (full["is_new_merchant"].to_numpy(dtype=np.int32), mask),
        "mrsq_x_velq": (mrs_q, vel_q),
        "mrsq_x_cvv": (mrs_q, cvv_s),
        "mrsq_x_auth": (mrs_q, cat_codes["auth_method"]),
        "mrsq_x_mcat": (mrs_q, cat_codes["merchant_category"]),
        "velq_x_tx24": (vel_q, tx_s),
        "age_x_auth": (age_s, cat_codes["auth_method"]),
        "age_x_mcat": (age_s, cat_codes["merchant_category"]),
        "disp_x_flags": (disp_s, mask),
    }
    for kname, (a_arr, b_arr) in inter_defs.items():
        # Unique collision-free 64-bit pairing
        pair_key = a_arr.astype(np.int64) * 100003 + b_arr.astype(np.int64)
        vc_p = pd.Series(pair_key).value_counts()
        grp_c_num[f"freq_inter_{kname}"] = pd.Series(pair_key).map(vc_p).to_numpy(dtype=np.float32)
        grp_c_keys[f"inter_{kname}"] = pair_key

    # 5. Group D: Original dataset exact-value lookups + out-of-dataset orig LightGBM model
    grp_d_num = {}
    if ORIG_CSV.exists():
        orig = pd.read_csv(ORIG_CSV)
        oy = orig[TARGET].astype(np.int32).to_numpy()
        oprior = float(oy.mean())
        for c in ALL_FEATURES:
            s_o = orig[c].astype(str) if c in CAT_COLS else orig[c]
            s_f = full[c].astype(str) if c in CAT_COLS else full[c]
            st = pd.DataFrame({"k": s_o, "y": oy}).groupby("k")["y"].agg(["sum", "count"])
            rate = (st["sum"] + 20.0 * oprior) / (st["count"] + 20.0)
            grp_d_num[f"orig_te_{c}"] = _clip_logit(s_f.map(rate).fillna(oprior).to_numpy(dtype=np.float32))
            grp_d_num[f"orig_cnt_{c}"] = s_f.map(st["count"]).fillna(0.0).to_numpy(dtype=np.float32)

        # Train compact regularized LGBM solely on original 20k rows
        X_orig = orig[ALL_FEATURES].copy()
        for c in BOOL_COLS:
            X_orig[c] = X_orig[c].astype(np.int8)
        for c in CAT_COLS:
            X_orig[c] = X_orig[c].astype("category")
        om = lgb.LGBMClassifier(
            n_estimators=250,
            learning_rate=0.04,
            max_depth=3,
            num_leaves=8,
            min_child_samples=50,
            colsample_bytree=0.7,
            subsample=0.8,
            subsample_freq=1,
            reg_lambda=5.0,
            n_jobs=-1,
            random_state=SEED,
            verbose=-1,
        )
        om.fit(X_orig, oy)
        grp_d_num["orig_lgb_logit"] = _clip_logit(om.predict_proba(raw_df)[:, 1])

    bundle = {
        "raw_tr": raw_df.iloc[:n_tr].reset_index(drop=True),
        "raw_te": raw_df.iloc[n_tr:].reset_index(drop=True),
        "a_num_tr": pd.DataFrame(grp_a_num).iloc[:n_tr].reset_index(drop=True),
        "a_num_te": pd.DataFrame(grp_a_num).iloc[n_tr:].reset_index(drop=True),
        "a_keys_tr": pd.DataFrame(grp_a_keys).iloc[:n_tr].reset_index(drop=True),
        "a_keys_te": pd.DataFrame(grp_a_keys).iloc[n_tr:].reset_index(drop=True),
        "b_num_tr": pd.DataFrame(grp_b_num).iloc[:n_tr].reset_index(drop=True),
        "b_num_te": pd.DataFrame(grp_b_num).iloc[n_tr:].reset_index(drop=True),
        "b_keys_tr": pd.DataFrame(grp_b_keys).iloc[:n_tr].reset_index(drop=True),
        "b_keys_te": pd.DataFrame(grp_b_keys).iloc[n_tr:].reset_index(drop=True),
        "c_num_tr": pd.DataFrame(grp_c_num).iloc[:n_tr].reset_index(drop=True),
        "c_num_te": pd.DataFrame(grp_c_num).iloc[n_tr:].reset_index(drop=True),
        "c_keys_tr": pd.DataFrame(grp_c_keys).iloc[:n_tr].reset_index(drop=True),
        "c_keys_te": pd.DataFrame(grp_c_keys).iloc[n_tr:].reset_index(drop=True),
        "d_num_tr": pd.DataFrame(grp_d_num).iloc[:n_tr].reset_index(drop=True),
        "d_num_te": pd.DataFrame(grp_d_num).iloc[n_tr:].reset_index(drop=True),
    }
    pd.to_pickle(bundle, cache_path)
    print(f"[features] Built & cached static features in {time.time() - t0:.1f}s -> {cache_path}")
    return bundle


def assemble_fold_features(
    bundle: dict[str, pd.DataFrame],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    y_all: np.ndarray,
    groups: Sequence[str] = ("A", "B", "C", "D"),
    te_seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Assemble strictly leak-free train, val, and test DataFrames for a single outer fold."""
    y_tr = y_all[tr_idx]
    tr_parts = [bundle["raw_tr"].iloc[tr_idx].reset_index(drop=True)]
    va_parts = [bundle["raw_tr"].iloc[va_idx].reset_index(drop=True)]
    te_parts = [bundle["raw_te"].reset_index(drop=True)]

    if "A" in groups:
        tr_parts.append(bundle["a_num_tr"].iloc[tr_idx].reset_index(drop=True))
        va_parts.append(bundle["a_num_tr"].iloc[va_idx].reset_index(drop=True))
        te_parts.append(bundle["a_num_te"].reset_index(drop=True))
        ka_tr = bundle["a_keys_tr"].iloc[tr_idx].reset_index(drop=True)
        ka_va = bundle["a_keys_tr"].iloc[va_idx].reset_index(drop=True)
        ka_te = bundle["a_keys_te"].reset_index(drop=True)
        te_a_tr, te_a_va, te_a_te = compute_nested_te_block(
            ka_tr, y_tr, ka_va, ka_te, smooths=(5.0, 25.0), seed=te_seed, prefix="teA"
        )
        tr_parts.append(te_a_tr)
        va_parts.append(te_a_va)
        te_parts.append(te_a_te)

    if "B" in groups:
        tr_parts.append(bundle["b_num_tr"].iloc[tr_idx].reset_index(drop=True))
        va_parts.append(bundle["b_num_tr"].iloc[va_idx].reset_index(drop=True))
        te_parts.append(bundle["b_num_te"].reset_index(drop=True))
        kb_tr = bundle["b_keys_tr"].iloc[tr_idx].reset_index(drop=True)
        kb_va = bundle["b_keys_tr"].iloc[va_idx].reset_index(drop=True)
        kb_te = bundle["b_keys_te"].reset_index(drop=True)
        te_b_tr, te_b_va, te_b_te = compute_nested_te_block(
            kb_tr, y_tr, kb_va, kb_te, smooths=(20.0, 80.0), seed=te_seed + 1, prefix="teB"
        )
        tr_parts.append(te_b_tr)
        va_parts.append(te_b_va)
        te_parts.append(te_b_te)

    if "C" in groups:
        tr_parts.append(bundle["c_num_tr"].iloc[tr_idx].reset_index(drop=True))
        va_parts.append(bundle["c_num_tr"].iloc[va_idx].reset_index(drop=True))
        te_parts.append(bundle["c_num_te"].reset_index(drop=True))
        kc_tr = bundle["c_keys_tr"].iloc[tr_idx].reset_index(drop=True)
        kc_va = bundle["c_keys_tr"].iloc[va_idx].reset_index(drop=True)
        kc_te = bundle["c_keys_te"].reset_index(drop=True)
        te_c_tr, te_c_va, te_c_te = compute_nested_te_block(
            kc_tr, y_tr, kc_va, kc_te, smooths=(20.0,), seed=te_seed + 2, prefix="teC"
        )
        tr_parts.append(te_c_tr)
        va_parts.append(te_c_va)
        te_parts.append(te_c_te)

    if "D" in groups and not bundle["d_num_tr"].empty:
        tr_parts.append(bundle["d_num_tr"].iloc[tr_idx].reset_index(drop=True))
        va_parts.append(bundle["d_num_tr"].iloc[va_idx].reset_index(drop=True))
        te_parts.append(bundle["d_num_te"].reset_index(drop=True))

    return (
        pd.concat(tr_parts, axis=1),
        pd.concat(va_parts, axis=1),
        pd.concat(te_parts, axis=1),
    )
