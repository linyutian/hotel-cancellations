"""Raw CSV -> one clean table of bookings with decision-time features and a split column.

    python -m hotels.prepare

The same `to_features` is used by `predict`, so training and scoring share one set of rules.
"""
import sys

import numpy as np
import pandas as pd

from hotels.config import (
    LABEL, LEAKY_COLUMNS, PROCESSED_FILE, RAW_FILE, SPLITS, SUSPECT_COLUMNS,
)

MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August", "September",
     "October", "November", "December"], start=1)}

# Raw columns that `to_features` needs from any input (training data or new bookings).
REQUIRED_RAW = [
    "hotel", "lead_time", "arrival_date_year", "arrival_date_month", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies", "meal",
    "market_segment", "distribution_channel", "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "reserved_room_type", "deposit_type", "agent", "company",
    "days_in_waiting_list", "customer_type", "adr", "total_of_special_requests",
]


def arrival_dates(df: pd.DataFrame) -> pd.Series:
    """Arrival date from year / month name / day; invalid combinations become NaT."""
    month = df["arrival_date_month"].astype(str).str.strip().str.capitalize().map(MONTHS)
    parts = pd.DataFrame({
        "year": pd.to_numeric(df["arrival_date_year"], errors="coerce"),
        "month": month,
        "day": pd.to_numeric(df["arrival_date_day_of_month"], errors="coerce"),
    })
    return pd.to_datetime(parts, errors="coerce")


def _id_or_none(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    missing = s.isin(["NULL", "nan", "", "None", "NA"])
    return s.where(~missing, "none").str.replace(r"\.0$", "", regex=True)


def to_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Decision-time features for each booking. Leaky and suspect columns are never read."""
    df = pd.DataFrame(index=raw.index)
    df["arrival_date"] = arrival_dates(raw)
    for c in ["hotel", "meal", "market_segment", "distribution_channel", "reserved_room_type",
              "deposit_type", "customer_type"]:
        df[c] = raw[c].astype(str).str.strip()
    # The data dictionary says "Undefined" and "SC" both mean no meal package.
    df["meal"] = df["meal"].replace({"Undefined": "SC"})
    df["agent"] = _id_or_none(raw["agent"])
    df["has_company"] = (_id_or_none(raw["company"]) != "none").astype(int)
    for c in ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children",
              "babies", "is_repeated_guest", "previous_cancellations",
              "previous_bookings_not_canceled", "days_in_waiting_list", "adr",
              "total_of_special_requests"]:
        df[c] = pd.to_numeric(raw[c], errors="coerce")
    df["children"] = df["children"].fillna(0)
    df["arrival_month"] = df["arrival_date"].dt.month
    df["arrival_dow"] = df["arrival_date"].dt.day_of_week
    return df


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Training-data cleaning. Returns the feature table (with label and split) and row counts."""
    df = to_features(raw)
    df[LABEL] = raw[LABEL].astype(int)
    counts = {"raw": len(df)}
    guests = df["adults"] + df["children"] + df["babies"]
    drop = {
        "zero_guests": guests == 0,
        "adr_negative": df["adr"] < 0,
        "adr_over_1000": df["adr"] > 1000,
        "bad_date": df["arrival_date"].isna(),
    }
    keep = np.ones(len(df), dtype=bool)
    for name, mask in drop.items():
        counts[name] = int((mask & keep).sum())
        keep &= ~mask.to_numpy()
    df = df[keep].copy()
    df["split"] = "other"
    for name, (start, end) in SPLITS.items():
        in_split = (df["arrival_date"] >= start) & (df["arrival_date"] < end)
        df.loc[in_split, "split"] = name
    df["arrival_week"] = df["arrival_date"].dt.to_period("W").dt.start_time
    counts["clean"] = len(df)
    assert not set(LEAKY_COLUMNS + SUSPECT_COLUMNS) & set(df.columns)
    return df.reset_index(drop=True), counts


def load() -> pd.DataFrame:
    if not PROCESSED_FILE.exists():
        raise FileNotFoundError(
            f"{PROCESSED_FILE} is missing; build it with: python -m hotels.prepare")
    return pd.read_parquet(PROCESSED_FILE)


def main() -> int:
    if not RAW_FILE.exists():
        print(f"error: {RAW_FILE} is missing; run: python -m hotels.download", file=sys.stderr)
        return 2
    df, counts = clean(pd.read_csv(RAW_FILE))
    PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED_FILE, index=False)
    print(f"wrote {PROCESSED_FILE.name}: {counts}")
    print(df.groupby("split")[LABEL].agg(["size", "mean"]).round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
