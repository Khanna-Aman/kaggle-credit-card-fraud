"""Paths, column groups and constants shared by every script.
"""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "playground-series-s6e11"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_SUB_PATH = DATA_DIR / "sample_submission.csv"

ORIG_DIR = ROOT_DIR / "data" / "original"
CACHE_DIR = ROOT_DIR / "data" / "cache"
OOF_DIR = ROOT_DIR / "oof"
SUB_DIR = ROOT_DIR / "submissions"

FOLDS_5_PATH = ROOT_DIR / "data" / "folds_5.npy"
FOLDS_10_PATH = ROOT_DIR / "data" / "folds_10.npy"

COMPETITION = "playground-series-s6e11"
TARGET = "is_fraud"
ID_COL = "id"
SEED = 42

CAT_COLS = [
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
]

BOOL_COLS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]

FLOAT_COLS = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]

INT_COLS = [
    "txn_count_last_24h",
    "card_age_months",
    "customer_age",
    "cvv_retry_count",
    "time_of_day_hour",
    "day_of_week",
    "prior_disputes",
]

NUM_COLS = FLOAT_COLS + INT_COLS
ALL_FEATURES = NUM_COLS + BOOL_COLS + CAT_COLS
