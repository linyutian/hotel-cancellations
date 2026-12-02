import numpy as np
import pandas as pd

from hotels.config import FEATURES, LEAKY_COLUMNS, SUSPECT_COLUMNS
from hotels.prepare import arrival_dates, clean, to_features


def test_leaky_and_suspect_columns_never_reach_features(make_raw):
    df = to_features(make_raw({}))
    assert not set(LEAKY_COLUMNS + SUSPECT_COLUMNS) & set(df.columns)
    assert set(FEATURES) <= set(df.columns)


def test_features_ignore_leaky_values(make_raw):
    """Changing only leaky columns must not change any feature."""
    a = to_features(make_raw({}))
    b = to_features(make_raw(dict(reservation_status="Canceled", assigned_room_type="K",
                                  required_car_parking_spaces=3, country="GBR", booking_changes=4)))
    pd.testing.assert_frame_equal(a, b)


def test_cleaning_rules(make_raw):
    raw = make_raw({}, dict(adults=0, children=0, babies=0), dict(adr=-5), dict(adr=5000),
                   dict(children=np.nan))
    df, counts = clean(raw)
    assert counts == {"raw": 5, "zero_guests": 1, "adr_negative": 1, "adr_over_1000": 1,
                      "bad_date": 0, "clean": 2}
    assert df["children"].isna().sum() == 0


def test_meal_and_ids(make_raw):
    df = to_features(make_raw(dict(meal="Undefined", agent="NULL", company="40"),
                              dict(agent=9.0)))
    assert df["meal"].tolist() == ["SC", "BB"]
    assert df["agent"].tolist() == ["none", "9"]
    assert df["has_company"].tolist() == [1, 0]


def test_invalid_date_is_nat(make_raw):
    d = arrival_dates(make_raw(dict(arrival_date_month="February", arrival_date_day_of_month=30),
                               dict(arrival_date_month="Smarch")))
    assert d.isna().all()


def test_splits_on_real_data(real):
    assert len(real) == 119_208
    s = real.groupby("split")["arrival_date"].agg(["min", "max"])
    assert s.loc["train", "max"] < s.loc["valid", "min"]
    assert s.loc["valid", "max"] < s.loc["test", "min"]
    assert str(s.loc["test", "min"].date()) == "2017-01-01"
    assert set(real["split"]) == {"train", "valid", "test"}


def test_download_failure_leaves_no_partial_file(tmp_path, monkeypatch):
    import urllib.request
    from hotels import download
    target = tmp_path / "hotels.csv"
    monkeypatch.setattr(download, "RAW_FILE", target)
    def fail(url, dest):
        open(dest, "w").write("partial")
        raise OSError("network down")
    monkeypatch.setattr(urllib.request, "urlretrieve", fail)
    assert download.main() == 2
    assert not target.exists() and not target.with_suffix(".part").exists()


def test_download_rejects_changed_file(tmp_path, monkeypatch):
    from hotels import download
    target = tmp_path / "hotels.csv"
    target.write_text("not the real data")
    monkeypatch.setattr(download, "RAW_FILE", target)
    assert download.main() == 2
