"""Unit tests for the pieces that decide the final score: rank transforms and the zero-fraud zones."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from make_sub import rank_normalise
from stack import FLAGS, L, zone_mask
from utils import logits_to_probs, probs_to_logits


def synthetic_rows(n, seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "merchant_risk_score": rng.uniform(0, 100, n),
        "velocity_score": rng.uniform(0, 10, n),
        "cvv_retry_count": rng.integers(0, 3, n),
        "prior_disputes": rng.integers(0, 3, n),
    })
    for f in FLAGS:
        df[f] = rng.random(n) < 0.1
    # fraud only above a risk floor, so a zero-fraud zone exists
    y = ((df.merchant_risk_score > 30) & (rng.random(n) < 0.2)).astype(int).to_numpy()
    return df, y


def test_rank_logit_keeps_order_and_ties():
    v = np.array([0.3, -2.0, 0.3, 7.5, 1.0])
    z = L(v)
    assert np.isfinite(z).all()
    assert z[0] == z[2]
    assert list(np.argsort(z, kind="stable")) == list(np.argsort(v, kind="stable"))


def test_rank_normalise_is_inside_unit_interval_and_keeps_order():
    p = np.random.default_rng(0).normal(size=1000)
    r = rank_normalise(p)
    assert (r > 0).all() and (r < 1).all()
    assert np.array_equal(np.argsort(r), np.argsort(p))
    assert abs(r.mean() - 0.5) < 1e-12


def test_logit_round_trip_and_clipping():
    p = np.array([0.0, 1e-9, 0.25, 0.5, 0.999, 1.0])
    z = probs_to_logits(p)
    assert np.isfinite(z).all()
    assert np.allclose(logits_to_probs(z)[2:5], p[2:5])


def test_zones_never_cover_a_fitting_fraud():
    fit, y = synthetic_rows(20000, seed=1)
    mask = zone_mask(fit, y, fit)
    assert mask.any(), "expected some rows in a zero-fraud zone"
    assert not (mask & (y == 1)).any()


def test_zones_cover_rows_below_every_fitting_fraud():
    fit, y = synthetic_rows(20000, seed=2)
    qry, _ = synthetic_rows(5000, seed=3)
    floor = fit.merchant_risk_score[y == 1].min()
    mask = zone_mask(fit, y, qry)
    assert mask[(qry.merchant_risk_score < 0.98 * floor).to_numpy()].all()
