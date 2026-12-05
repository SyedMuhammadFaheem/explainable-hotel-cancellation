"""Download, clean and split the Hotel Booking Demand data.

Run `python -m src.data` to fetch the raw CSV and print the split summary.
"""
import hashlib
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "hotels.csv"
URL = ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/"
       "data/2020/2020-02-11/hotels.csv")
SHA256 = "7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06"
SEED = 42
TARGET = "is_canceled"

# Columns removed before modelling, with the reason (see leakage audit in the EDA notebook).
DROPPED = {
    "reservation_status": "is the outcome (Canceled / Check-Out / No-Show)",
    "reservation_status_date": "date of the final status, known only after the outcome",
    "assigned_room_type": "assigned at check-in; mismatch cancels 5% vs 42%",
    "booking_changes": "accumulates until check-in or cancellation",
    "country": "reportedly filled at check-in; PRT over-represented among cancellations",
    "required_car_parking_spaces": "0% cancellations among 7,416 rows with parking -> recorded at check-in",
    "agent": "ID",
    "company": "ID, ~94% missing",
    "arrival_date_week_number": "redundant with month + day",
    "arrival_date_year": "future years would fall outside the training range",
}
CAT = ["hotel", "arrival_date_month", "meal", "market_segment",
       "distribution_channel", "reserved_room_type", "deposit_type", "customer_type"]
NUM = ["lead_time", "arrival_date_day_of_month", "stays_in_weekend_nights",
       "stays_in_week_nights", "adults", "children", "babies", "is_repeated_guest",
       "previous_cancellations", "previous_bookings_not_canceled",
       "days_in_waiting_list", "adr", "total_of_special_requests"]
FEATURES = CAT + NUM  # order used by the encoded matrix the explainers see


def download() -> Path:
    if not RAW.exists():
        RAW.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, RAW)
    digest = hashlib.sha256(RAW.read_bytes()).hexdigest()
    assert digest == SHA256, f"unexpected data file hash {digest}"
    return RAW


def load_clean() -> pd.DataFrame:
    df = pd.read_csv(download())
    assert df.shape == (119390, 32), df.shape
    df = df.drop(columns=[c for c in DROPPED if c != "arrival_date_year"])
    df["children"] = df["children"].fillna(0).astype(int)
    df["meal"] = df["meal"].replace("Undefined", "SC")  # same meaning per dataset paper
    keep = (
        (df.adults + df.children + df.babies > 0)
        & (df.stays_in_weekend_nights + df.stays_in_week_nights > 0)
        & (df.adr >= 0)
        & (df.market_segment != "Undefined")
        & (df.distribution_channel != "Undefined")
    )
    # arrival_date_year is kept only as metadata for the temporal robustness check.
    df = df.loc[keep, FEATURES + [TARGET, "arrival_date_year"]].reset_index(drop=True)
    # Identical feature rows share a group so they never straddle train/test or CV folds.
    df["group"] = pd.util.hash_pandas_object(df[FEATURES], index=False).factorize()[0]
    assert len(df) >= 25_000 and len(FEATURES) > 15
    return df


def split(df: pd.DataFrame):
    """Stratified, group-aware 80/20 split (first fold of a 5-fold StratifiedGroupKFold)."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    tr, te = next(sgkf.split(df, df[TARGET], df["group"]))
    train, test = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
    assert not set(train.group) & set(test.group)
    return train, test


if __name__ == "__main__":
    df = load_clean()
    train, test = split(df)
    print(f"clean: {df.shape}, features={len(FEATURES)}, groups={df.group.nunique()}")
    for name, d in [("train", train), ("test", test)]:
        print(f"{name}: {len(d)} rows, cancel rate {d[TARGET].mean():.4f}")
