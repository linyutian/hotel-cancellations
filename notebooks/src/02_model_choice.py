# %% [markdown]
# # 02 · Baselines and model choice (validation period only)
# Fit on arrivals Jul 2015 – Jun 2016, judge on Jul – Dec 2016. The 2017 test period is not
# touched here. Output: `results/experiments.csv` and `results/choice.json`.

# %%
import json
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, average_precision_score
from hotels.config import RESULTS, CHOSEN_MODEL
from hotels.prepare import load
from hotels.models import LogReg, GBM, rule_flag, rule_score
from hotels.metrics import summary, at_count, week_bootstrap, calibration_table

df = load()
tr, va = df[df.split == "train"], df[df.split == "valid"].reset_index(drop=True)
y = va["is_canceled"]
print(len(tr), "train /", len(va), "validation bookings")

# %% [markdown]
# ## Non-AI rule
# Flag a booking if it has a non-refundable deposit, the guest cancelled before, or it was booked
# more than N days ahead. N is the value that maximises F1 **on the training year**.

# %%
grid = list(range(30, 520, 10))
f1 = pd.Series({n: f1_score(tr["is_canceled"], rule_flag(tr, n)) for n in grid})
lead_days = int(f1.idxmax())
print("rule threshold N =", lead_days, "days; training F1 =", round(f1.max(), 3))
flag = rule_flag(va, lead_days)
print(f"validation: flags {flag.mean():.1%} of bookings, precision {y[flag].mean():.3f}, "
      f"recall {y[flag].sum() / y.sum():.3f}")

# %% [markdown]
# ## Models
# Logistic regression over a small grid of regularisation strengths; LightGBM over leaves ×
# learning rate with early stopping on the validation set.

# %%
rows, scores = [], {}
def log(name, params, p):
    s = summary(y, p); rows.append({"model": name, "params": json.dumps(params), **s}); return s

scores["rule"] = rule_score(va, lead_days)
log("rule", {"lead_days": lead_days}, scores["rule"])
scores["prevalence"] = np.full(len(va), tr["is_canceled"].mean())
for C in [0.01, 0.1, 1, 10]:
    scores[f"logreg C={C}"] = LogReg(C).fit(tr).predict(va)
    log("logreg", {"C": C}, scores[f"logreg C={C}"])
for nl in [15, 31, 63]:
    for lr in [0.03, 0.1]:
        g = GBM(num_leaves=nl, learning_rate=lr, n_estimators=2000).fit(tr, valid=va)
        scores[f"lightgbm {nl}/{lr}"] = g.predict(va)
        log("lightgbm", {"num_leaves": nl, "learning_rate": lr, "n_estimators": int(g.best_iteration)},
            scores[f"lightgbm {nl}/{lr}"])
exp = pd.DataFrame(rows).assign(period="validation")
exp.to_csv(RESULTS / "experiments.csv", index=False)
exp.drop(columns=["period"]).round(3)

# %% [markdown]
# ## Is the best LightGBM better than the best logistic regression?
# Difference in PR-AUC with a 95% interval from resampling arrival weeks.

# %%
best_lr = exp[exp.model == "logreg"].sort_values("pr_auc").iloc[-1]
best_gb = exp[exp.model == "lightgbm"].sort_values("pr_auc").iloc[-1]
k_lr = f"logreg C={json.loads(best_lr.params)['C']}"
p_gb = json.loads(best_gb.params)
k_gb = f"lightgbm {p_gb['num_leaves']}/{p_gb['learning_rate']}"
va2 = va.assign(p_lr=scores[k_lr], p_gb=scores[k_gb])
diff = lambda d: average_precision_score(d.is_canceled, d.p_gb) - average_precision_score(d.is_canceled, d.p_lr)
lo, hi = week_bootstrap(va2, diff, n=500)
print(f"{k_gb} minus {k_lr}: {diff(va2):+.4f} PR-AUC, 95% CI [{lo:+.4f}, {hi:+.4f}]")

# %% [markdown]
# ## Model vs rule, flagging the same number of bookings

# %%
k = int(flag.sum())
for name in [k_lr, k_gb]:
    prec, rec = at_count(y, scores[name], k)
    print(f"{name}: precision {prec:.3f}, recall {rec:.3f} at the rule's {k} flags "
          f"(rule: {y[flag].mean():.3f}, {y[flag].sum()/y.sum():.3f})")

# %% [markdown]
# ## Calibration
# Overbooking adds probabilities up, so totals matter, not just the ranking.

# %%
for name in [k_lr, k_gb]:
    print(f"{name}: predicted {scores[name].sum():.0f} cancellations, actual {y.sum()}")
calibration_table(y, scores[k_lr]).round(3)

# %% [markdown]
# Both models under-predict the total on the validation half-year by about 14–20%: the
# cancellation rate rose relative to the training year (notebook 01). Logistic regression is
# closer. We do not recalibrate on the validation period because the shift is in time, not in
# the model; this is reported as a limitation, and the overbooking comparison shows its cost.
#
# ## Choice
# The two model families are within noise on PR-AUC. **Logistic regression is chosen**: as good,
# better calibrated (lower Brier score), faster, and its coefficients can be read.

# %%
choice = {"model": {"kind": "logreg", "C": float(json.loads(best_lr.params)["C"])},
          "rule_lead_days": lead_days,
          "validation": {"lightgbm_minus_logreg_pr_auc": [diff(va2), lo, hi]}}
assert choice["model"] == CHOSEN_MODEL, "update CHOSEN_MODEL in config.py to match"
(RESULTS / "choice.json").write_text(json.dumps(choice, indent=2))
choice
