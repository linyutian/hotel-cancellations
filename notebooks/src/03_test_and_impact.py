# %% [markdown]
# # 03 · Test period (scored once) and business impact
# The choice from notebook 02 is frozen: logistic regression (C = 0.1) and the rule with its
# training-year threshold. Both are refit/applied on all of 2015–16 and scored on **2017 arrivals
# (Jan–Aug), which no earlier step used**. Output: `results/metrics.json` and figures.

# %%
import json
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from hotels.config import RESULTS, WALK_COST_MULTIPLE, WALK_COST_SENSITIVITY
from hotels.prepare import load
from hotels.train import fit_final
from hotels.models import GBM, rule_flag, rule_score
from hotels.metrics import summary, at_count, week_bootstrap, calibration_table, nightly, overbooking_cost
from hotels import plots

choice = json.loads((RESULTS / "choice.json").read_text())
N = choice["rule_lead_days"]
df = load()
past = df[df.split.isin(["train", "valid"])]
te = df[df.split == "test"].reset_index(drop=True)
y = te["is_canceled"]
model = fit_final(df)
te["p"] = model.predict(te)
te["rule"] = rule_score(te, N)
hist_rate = past.groupby("hotel")["is_canceled"].mean()
te["p_hist"] = te["hotel"].map(hist_rate)
print(len(past), "bookings to fit;", len(te), "test bookings;", f"test cancel rate {y.mean():.3f}")
print("historical rate by hotel:", hist_rate.round(3).to_dict())

# %% [markdown]
# ## Headline: ranking quality on 2017
# LightGBM (the runner-up) is also scored, for transparency only; it played no part in the choice.

# %%
gbm_params = json.loads(pd.read_csv(RESULTS / "experiments.csv").query("model=='lightgbm'")
                        .sort_values("pr_auc").iloc[-1]["params"])
te["p_gbm"] = GBM(**gbm_params).fit(past).predict(te)
# The historical rate is one number per hotel (tied scores), so it is not a ranking baseline; a
# random order finds cancellations at the base rate (PR-AUC = test cancel rate).
res = {name: summary(y, te[col]) for name, col in
       [("model", "p"), ("rule", "rule"), ("lightgbm", "p_gbm")]}
table = pd.DataFrame(res).T
table[["pr_auc", "roc_auc", "precision_top10", "recall_top10", "precision_top20", "recall_top20"]].round(3)

# %%
ci = {}
for name, col in [("model", "p"), ("rule", "rule")]:
    ci[f"{name}_pr_auc"] = week_bootstrap(te, lambda d, c=col: average_precision_score(d.is_canceled, d[c]))
ci["model_minus_rule_pr_auc"] = week_bootstrap(
    te, lambda d: average_precision_score(d.is_canceled, d.p) - average_precision_score(d.is_canceled, d.rule))
{k: np.round(v, 3).tolist() for k, v in ci.items()}

# %% [markdown]
# ## Model vs rule, flagging the same number of bookings
# The rule is a yes/no list. Give the model the same number of flags and compare.

# %%
flag = rule_flag(te, N)
k = int(flag.sum())
m_prec, m_rec = at_count(y, te["p"], k)
r_prec, r_rec = y[flag].mean(), y[flag].sum() / y.sum()
def prec_gap(d):
    f = rule_flag(d, N); kk = int(f.sum())
    return at_count(d.is_canceled, d.p, kk)[0] - d.is_canceled[f].mean()
gap_ci = week_bootstrap(te, prec_gap)
same_k = {"flags": k, "share_flagged": k / len(te), "rule_precision": r_prec, "rule_recall": r_rec,
          "model_precision": m_prec, "model_recall": m_rec, "precision_gap_ci": gap_ci.tolist()}
print(f"Flagging {k} bookings ({k/len(te):.1%}): rule precision {r_prec:.3f} / recall {r_rec:.3f}; "
      f"model {m_prec:.3f} / {m_rec:.3f}; gap 95% CI [{gap_ci[0]:+.3f}, {gap_ci[1]:+.3f}]")

# %% [markdown]
# ## Capture curve
# Work down each list from the riskiest booking: what share of all 2017 cancellations has been
# found after contacting x% of bookings?

# %%
def capture(score):
    order = np.argsort(-np.asarray(score), kind="stable")
    return np.r_[0, np.cumsum(y.to_numpy()[order]) / y.sum()]
xs = np.linspace(0, 1, len(te) + 1)
curves = {"model": capture(te["p"]), "rule": capture(te["rule"]), "hindsight": capture(y)}

def draw(ax, c):
    ax.plot(xs, curves["hindsight"], color=c["neutral"], lw=1.2, ls=":", label="Perfect hindsight")
    ax.plot(xs, curves["model"], color=c["model"], label="Model (logistic regression)")
    ax.plot(xs, curves["rule"], color=c["rule"], label="No-ML rule")
    ax.plot([0, 1], [0, 1], color=c["neutral"], lw=1, label="Random order")
    ax.axvline(0.2, color=c["grid"], lw=1)
    i = int(0.2 * len(te))
    for key, col in [("model", "model"), ("rule", "rule")]:
        ax.annotate(f"{curves[key][i]:.0%}", (0.2, curves[key][i]), xytext=(6, -4),
                    textcoords="offset points", color=c["text"], fontsize=9)
    ax.set_xlabel("Share of 2017 bookings contacted, riskiest first")
    ax.set_ylabel("Share of all cancellations found")
    for a in (ax.xaxis, ax.yaxis): a.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.legend(loc="lower right")
    ax.set_title("Cancellations found when contacting the riskiest bookings first (2017)", loc="left", fontsize=11)

plots.save(draw, "capture_curve")
print({k2: round(float(v[i]), 3) for k2, v in curves.items() for i in [int(0.2 * len(te))]})

# %% [markdown]
# ## Calibration and totals

# %%
cal = calibration_table(y, te["p"])
print(f"predicted {te.p.sum():.0f} cancellations vs actual {y.sum()} "
      f"({te.p.sum()/y.sum()-1:+.1%}); historical rate predicts {te.p_hist.sum():.0f}")

def draw(ax, c):
    ax.plot([0, 1], [0, 1], color=c["neutral"], lw=1, label="Perfectly calibrated")
    ax.plot(cal["predicted"], cal["actual"], color=c["model"], marker="o", ms=6, label="Model, 10 equal-size groups")
    ax.set_xlabel("Predicted probability of cancelling"); ax.set_ylabel("Actual share cancelled")
    for a in (ax.xaxis, ax.yaxis): a.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(loc="upper left")
    ax.set_title("Predicted vs actual cancellation rate (2017)", loc="left", fontsize=11)

plots.save(draw, "calibration", size=(5.5, 4.2))
cal.round(3)

# %% [markdown]
# ## Where it still fails
# Ranking quality and calibration by group. Non-refundable bookings are the easy 99% case; the
# real test is everything else.

# %%
te["lead_band"] = pd.cut(te["lead_time"], [-1, 7, 30, 90, 180, 365, 1000],
                         labels=["0–7", "8–30", "31–90", "91–180", "181–365", ">365"])
def by(col):
    g = te.groupby(col, observed=True)
    return pd.DataFrame({
        "bookings": g.size(), "actual_rate": g.is_canceled.mean(), "predicted_rate": g.p.mean(),
        "pr_auc_model": g.apply(lambda d: average_precision_score(d.is_canceled, d.p) if d.is_canceled.nunique() > 1 else np.nan),
        "pr_auc_rule": g.apply(lambda d: average_precision_score(d.is_canceled, d.rule) if d.is_canceled.nunique() > 1 else np.nan),
    }).round(3)
fails = {c: by(c) for c in ["hotel", "deposit_type", "market_segment", "lead_band"]}
for c, t in fails.items():
    print(t.to_string(), "\n")
nr = te.deposit_type != "Non Refund"
excl_nr = {"model": summary(y[nr], te.p[nr]), "rule": summary(y[nr], te.rule[nr]),
           "prevalence": float(y[nr].mean())}
print("excluding Non Refund: model PR-AUC", round(excl_nr["model"]["pr_auc"], 3),
      "rule", round(excl_nr["rule"]["pr_auc"], 3), "base rate", round(excl_nr["prevalence"], 3))

# %% [markdown]
# Largest misses among the bookings the model was most sure would stay:

# %%
te[(te.p < 0.1) & (y == 1)].groupby(["hotel", "market_segment"]).size().sort_values(ascending=False).head(6)

# %% [markdown]
# ## Business impact: overbooking
# For each hotel and arrival date in 2017, overbook by the expected number of cancellations
# (rounded). Too few → empty rooms (each costs that night's average rate, ADR). Too many → walked
# guests (each costs 2× ADR, an **assumption**; 1.5× and 3× shown). Every night is assumed sold out
# (the data has no room counts), so these are **upper bounds**. One night per booking, keyed by
# arrival date. The non-AI policy multiplies each hotel's 2015–16 cancellation rate by the
# bookings that night.

# %%
te["p_none"] = 0.0
# Sensitivity, added AFTER the first test run: a stronger no-ML policy using the 2015-16 rate per
# hotel x deposit type (non-refundable blocks cancel 99% of the time). Reported as post hoc.
hist2 = past.groupby(["hotel", "deposit_type"])["is_canceled"].mean()
te["p_hist2"] = [hist2.get((h, d), hist_rate[h]) for h, d in zip(te.hotel, te.deposit_type)]
policies = {"No overbooking": "p_none", "Historical rate (no ML)": "p_hist",
            "Historical rate by deposit type (no ML, post hoc)": "p_hist2", "Model": "p"}
cost = {}
for mult in WALK_COST_SENSITIVITY:
    for name, col in policies.items():
        n = overbooking_cost(nightly(te, col), mult)
        cost[(mult, name)] = {"cost_eur": n.cost.sum(), "empty_rooms": n.empty_rooms.sum(),
                              "walked": n.walked.sum(), "nights": len(n),
                              "mean_abs_error": (n.expected - n.actual).abs().mean()}
cost_df = pd.DataFrame(cost).T
cost_df.index.names = ["walk_multiple", "policy"]
cost_df.round(1)

# %%
night = nightly(te, "p").merge(
    nightly(te, "p_hist")[["hotel", "arrival_date", "expected"]].rename(columns={"expected": "expected_hist"}),
    on=["hotel", "arrival_date"])
def saving(idx):
    n = night.iloc[idx]
    a = overbooking_cost(n.assign(expected=n.expected_hist), WALK_COST_MULTIPLE).cost.sum()
    b = overbooking_cost(n, WALK_COST_MULTIPLE).cost.sum()
    return a - b
rng = np.random.default_rng(0)
# resample whole weeks of nights
wk = night.arrival_date.dt.to_period("W").to_numpy()
groups = [np.flatnonzero(wk == w) for w in np.unique(wk)]
boot = [saving(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(1000)]
save_pt = saving(np.arange(len(night)))
save_ci = np.quantile(boot, [0.025, 0.975])
base = cost_df.loc[(WALK_COST_MULTIPLE, "Historical rate (no ML)"), "cost_eur"]
print(f"Model saves €{save_pt:,.0f} vs the historical-rate policy over Jan–Aug 2017 "
      f"({save_pt/base:.0%} of its cost), 95% CI €{save_ci[0]:,.0f} to €{save_ci[1]:,.0f}")

# %%
c2 = cost_df.xs(WALK_COST_MULTIPLE)
def draw(ax, c):
    names = ["No overbooking", "Historical rate (no ML)", "Model"]
    vals = [c2.loc[n, "cost_eur"] / 1000 for n in names]
    cols = [c["neutral"], c["hist"], c["model"]]
    bars = ax.barh(names[::-1], vals[::-1], color=cols[::-1], height=0.55)
    for b, v in zip(bars, vals[::-1]):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f"  €{v:,.0f}k", va="center",
                color=c["text"], fontsize=10)
    ax.set_xlabel("Cost of empty rooms plus walked guests, Jan–Aug 2017 (€ thousands)")
    ax.set_xlim(0, max(vals) * 1.18); ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.set_title("Overbooking cost by policy (walked guest = 2× nightly rate)", loc="left", fontsize=11)

plots.save(draw, "overbooking_cost", size=(7, 3))

# %% [markdown]
# ## Save results

# %%
out = {
    "test_period": "2017-01-01 to 2017-08-31", "test_bookings": len(te), "test_cancel_rate": float(y.mean()),
    "rule_lead_days": N, "headline": table.to_dict(orient="index"),
    "ci": {k2: [float(x) for x in v] for k2, v in ci.items()}, "same_count": same_k,
    "capture_at_20pct": {k2: float(v[int(0.2 * len(te))]) for k2, v in curves.items()},
    "excluding_non_refund": excl_nr,
    "totals": {"actual": int(y.sum()), "model": float(te.p.sum()), "historical_rate": float(te.p_hist.sum()),
           "historical_rate_by_deposit": float(te.p_hist2.sum())},
    "overbooking": {f"{m}x|{p}": v for (m, p), v in cost.items()},
    "overbooking_saving_vs_hist_eur": [float(save_pt), *map(float, save_ci)],
    "failures": {c: t.reset_index().to_dict(orient="records") for c, t in fails.items()},
}
(RESULTS / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
print("wrote results/metrics.json")
