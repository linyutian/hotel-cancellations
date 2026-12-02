"""Score new bookings: probability of cancellation for each row of a CSV in the raw data's format.

    python -m hotels.predict bookings.csv [-o scored.csv]

Bad input stops with a one-line message and exit code 2; recoverable problems are warnings.
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hotels.config import LEAKY_COLUMNS, MODEL_FILE, SUSPECT_COLUMNS
from hotels.prepare import REQUIRED_RAW, to_features

NONNEGATIVE = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults",
               "children", "babies", "is_repeated_guest", "previous_cancellations",
               "previous_bookings_not_canceled", "days_in_waiting_list", "adr",
               "total_of_special_requests"]


class InputError(ValueError):
    """Input the model cannot score; the message says what to fix."""


def _rows(mask, limit=10) -> str:
    idx = np.flatnonzero(np.asarray(mask)) + 2   # +2: header line, 1-based rows as in a spreadsheet
    more = f" (+{len(idx) - limit} more)" if len(idx) > limit else ""
    return ", ".join(map(str, idx[:limit])) + more


def validate(raw: pd.DataFrame, warn=print) -> pd.DataFrame:
    """Check a raw bookings table and return its features. Raises InputError on bad input."""
    if raw.empty:
        raise InputError("the file has no bookings")
    raw = raw.rename(columns=lambda c: str(c).strip())
    missing = [c for c in REQUIRED_RAW if c not in raw.columns]
    if missing:
        raise InputError(f"missing required columns: {', '.join(missing)}")
    ignored = [c for c in LEAKY_COLUMNS + SUSPECT_COLUMNS + ["is_canceled"] if c in raw.columns]
    if ignored:
        warn(f"warning: ignoring columns not known at booking time: {', '.join(ignored)}")
    # Check numbers on the raw values, before to_features fills blanks (only `children` may be blank).
    for c in NONNEGATIVE:
        values = pd.to_numeric(raw[c], errors="coerce")
        blank = raw[c].isna() | raw[c].astype(str).str.strip().eq("")
        allowed_blank = blank if c == "children" else pd.Series(False, index=raw.index)
        bad = (values.isna() & ~allowed_blank) | (values < 0) | np.isinf(values)
        if bad.any():
            raise InputError(f"'{c}' must be a non-negative number; bad rows: {_rows(bad)}")
    flag = pd.to_numeric(raw["is_repeated_guest"], errors="coerce")
    if not flag.isin([0, 1]).all():
        raise InputError(f"'is_repeated_guest' must be 0 or 1; bad rows: {_rows(~flag.isin([0, 1]))}")
    df = to_features(raw)
    bad_date = df["arrival_date"].isna()
    if bad_date.any():
        raise InputError(f"invalid arrival date (year, month name, day); bad rows: {_rows(bad_date)}")
    no_guests = (df["adults"] + df["children"] + df["babies"]) == 0
    if no_guests.any():
        warn(f"warning: {no_guests.sum()} booking(s) with zero guests, scored but flagged "
             f"(rows {_rows(no_guests)})")
    return df


def score(raw: pd.DataFrame, model, warn=print) -> pd.DataFrame:
    df = validate(raw, warn)
    unknown = {c: n for c, n in model.vocab.unknown(df).items() if n}
    if unknown:
        warn("warning: values not seen in training are scored as 'other': "
             + ", ".join(f"{c} ({n})" for c, n in unknown.items()))
    out = raw.copy()
    out["p_cancel"] = model.predict(df).round(4)
    out["zero_guests"] = (df["adults"] + df["children"] + df["babies"]) == 0
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", type=Path)
    ap.add_argument("-o", "--output", type=Path, default=None)
    ap.add_argument("--model", type=Path, default=MODEL_FILE)
    a = ap.parse_args(argv)
    warn = lambda m: print(m, file=sys.stderr)  # noqa: E731
    try:
        if not a.model.exists():
            raise InputError(f"no saved model at {a.model}; build it with: "
                             "python -m hotels.prepare && python -m hotels.train")
        if not a.csv.exists():
            raise InputError(f"file not found: {a.csv}")
        try:
            raw = pd.read_csv(a.csv)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as e:
            raise InputError(f"could not read {a.csv} as CSV: {e}") from None
        try:
            with open(a.model, "rb") as f:
                model = pickle.load(f)
            model.vocab.cat  # models saved by an older version of the code lack this
        except (pickle.UnpicklingError, AttributeError, EOFError, ImportError) as e:
            raise InputError(f"could not load the model at {a.model} ({e}); rebuild it with: "
                             "python -m hotels.train") from None
        out = score(raw, model, warn)
    except InputError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    dest = a.output or a.csv.with_name(a.csv.stem + "_scored.csv")
    out.to_csv(dest, index=False)
    print(f"scored {len(out)} booking(s) -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
