import pickle

import numpy as np
import pandas as pd
import pytest

from hotels.config import LABEL
from hotels.models import LogReg
from hotels.predict import InputError, main, score, validate
from hotels.prepare import clean


@pytest.fixture
def model(make_raw):
    rows = []
    for i in range(200):
        rows.append(dict(lead_time=i, is_canceled=int(i > 100), deposit_type="No Deposit",
                         market_segment=["Online TA", "Groups"][i % 2]))
    df, _ = clean(make_raw(*rows))
    return LogReg(C=1.0).fit(df)


def test_scores_valid_input(make_raw, model):
    out = score(make_raw({}, dict(lead_time=300)), model, warn=lambda m: None)
    assert out["p_cancel"].between(0, 1).all()
    assert out["p_cancel"].iloc[1] > out["p_cancel"].iloc[0]


@pytest.mark.parametrize("change, message", [
    (lambda r: r.drop(columns=["lead_time", "adr"]), "missing required columns: lead_time, adr"),
    (lambda r: r.assign(lead_time=["x", 5]), "'lead_time' must be a non-negative number; bad rows: 2"),
    (lambda r: r.assign(adr=[100, -1]), "'adr' must be a non-negative number; bad rows: 3"),
    (lambda r: r.assign(arrival_date_day_of_month=[31, 5], arrival_date_month=["April", "May"]),
     "invalid arrival date"),
    (lambda r: r.iloc[0:0], "no bookings"),
    (lambda r: r.assign(children=["abc", 1]), "'children' must be a non-negative number; bad rows: 2"),
    (lambda r: r.assign(adr=["inf", 50]), "'adr' must be a non-negative number; bad rows: 2"),
    (lambda r: r.assign(adr=[100, None]), "'adr' must be a non-negative number; bad rows: 3"),
    (lambda r: r.assign(is_repeated_guest=[5, 0]), "'is_repeated_guest' must be 0 or 1; bad rows: 2"),
])
def test_bad_input_raises(make_raw, change, message):
    with pytest.raises(InputError, match=message.replace("(", r"\(")):
        validate(change(make_raw({}, {})), warn=lambda m: None)


def test_warnings(make_raw, model):
    msgs = []
    raw = make_raw(dict(adults=0), dict(market_segment="Space Tourism"))
    out = score(raw, model, warn=msgs.append)
    text = " ".join(msgs)
    assert "ignoring columns not known at booking time" in text and "reservation_status" in text
    assert "zero guests" in text
    assert "market_segment (1)" in text
    assert out["zero_guests"].tolist() == [True, False]


def test_blank_children_allowed(make_raw, model):
    out = score(make_raw(dict(children=np.nan)), model, warn=lambda m: None)
    assert len(out) == 1


def test_cli_exit_codes(tmp_path, make_raw, model, capsys):
    mpath = tmp_path / "m.pkl"
    mpath.write_bytes(pickle.dumps(model))
    good = tmp_path / "b.csv"; make_raw({}).to_csv(good, index=False)
    assert main([str(good), "--model", str(mpath)]) == 0
    assert pd.read_csv(tmp_path / "b_scored.csv")["p_cancel"].notna().all()
    assert main([str(tmp_path / "nope.csv"), "--model", str(mpath)]) == 2
    empty = tmp_path / "e.csv"; empty.write_text("")
    assert main([str(empty), "--model", str(mpath)]) == 2
    assert main([str(good), "--model", str(tmp_path / "missing.pkl")]) == 2
    broken = tmp_path / "broken.pkl"; broken.write_bytes(b"not a model")
    assert main([str(good), "--model", str(broken)]) == 2
    err = capsys.readouterr().err
    assert "file not found" in err and "could not read" in err and "no saved model" in err
    assert "could not load the model" in err
