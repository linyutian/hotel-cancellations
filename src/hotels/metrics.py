"""Evaluation: ranking quality, probability quality, week-bootstrap CIs and the overbooking cost."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def top_k(y, score, frac):
    """Precision and recall among the `frac` share of bookings with the highest score."""
    y = np.asarray(y)
    k = max(1, int(round(frac * len(y))))
    idx = np.argsort(-np.asarray(score), kind="stable")[:k]
    hits = y[idx].sum()
    return hits / k, hits / max(y.sum(), 1)


def at_count(y, score, k):
    """Precision when flagging exactly the top `k` bookings (used to match the rule's count)."""
    y = np.asarray(y)
    idx = np.argsort(-np.asarray(score), kind="stable")[:k]
    return y[idx].mean(), y[idx].sum() / max(y.sum(), 1)


def summary(y, p) -> dict:
    """All headline metrics for one score vector. Probability metrics need p in [0, 1]."""
    y, p = np.asarray(y), np.asarray(p)
    out = {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p)}
    for f in (0.10, 0.20):
        out[f"precision_top{int(f*100)}"], out[f"recall_top{int(f*100)}"] = top_k(y, p, f)
    if p.min() >= 0 and p.max() <= 1:
        out.update(brier=brier_score_loss(y, p), log_loss=log_loss(y, p),
                   predicted_total=p.sum(), actual_total=y.sum())
    return out


def week_bootstrap(df, fn, n=1000, seed=0, week_col="arrival_week"):
    """Resample whole arrival weeks with replacement; returns the 2.5% and 97.5% quantiles of fn.

    Bookings in the same week share demand shocks and group bookings, so weeks (not rows) are the
    unit of resampling."""
    rng = np.random.default_rng(seed)
    groups = [g.index.to_numpy() for _, g in df.groupby(week_col)]
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(fn(df.loc[np.concatenate([groups[i] for i in pick])]))
    return np.quantile(vals, [0.025, 0.975])


def calibration_table(y, p, bins=10):
    d = pd.DataFrame({"y": y, "p": p})
    d["bin"] = pd.qcut(d["p"], bins, duplicates="drop")
    return d.groupby("bin", observed=True).agg(predicted=("p", "mean"), actual=("y", "mean"),
                                               n=("y", "size"))


# ---------------------------------------------------------------- overbooking
def nightly(df, expected_col):
    """Per hotel and arrival date: bookings, actual cancellations, expected cancellations, mean ADR."""
    g = df.groupby(["hotel", "arrival_date"])
    return pd.DataFrame({
        "bookings": g.size(),
        "actual": g["is_canceled"].sum(),
        "expected": g[expected_col].sum(),
        "adr": g["adr"].mean(),
    }).reset_index()


def overbooking_cost(night: pd.DataFrame, walk_multiple: float) -> pd.DataFrame:
    """Cost of overbooking by round(expected) rooms on each night, assuming every night sells out.

    Too few overbooked -> empty rooms, each costs one night's ADR.
    Too many overbooked -> walked guests, each costs walk_multiple x ADR."""
    o = night["expected"].round()
    empty = (night["actual"] - o).clip(lower=0)
    walked = (o - night["actual"]).clip(lower=0)
    return night.assign(overbook=o, empty_rooms=empty, walked=walked,
                        cost=empty * night["adr"] + walked * walk_multiple * night["adr"])
