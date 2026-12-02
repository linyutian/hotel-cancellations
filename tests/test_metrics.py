import numpy as np
import pandas as pd

from hotels.metrics import at_count, overbooking_cost, top_k, week_bootstrap


def test_top_k_and_at_count():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    s = np.arange(10, 0, -1)          # first row highest score
    assert top_k(y, s, 0.2) == (0.5, 1 / 3)
    assert at_count(y, s, 3) == (2 / 3, 2 / 3)


def test_overbooking_cost():
    night = pd.DataFrame({"actual": [5, 2, 3], "expected": [3.4, 4.6, 3.0], "adr": [100, 100, 50]})
    c = overbooking_cost(night, walk_multiple=2.0)
    assert c["empty_rooms"].tolist() == [2, 0, 0]      # overbooked 3, 5 cancelled -> 2 empty
    assert c["walked"].tolist() == [0, 3, 0]           # overbooked 5, 2 cancelled -> 3 walked
    assert c["cost"].tolist() == [200, 600, 0]


def test_week_bootstrap_brackets_point_estimate():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"arrival_week": np.repeat(np.arange(50), 20), "x": rng.normal(size=1000)})
    lo, hi = week_bootstrap(df, lambda d: d["x"].mean(), n=200)
    assert lo < df["x"].mean() < hi
