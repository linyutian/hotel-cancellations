# %% [markdown]
# # 01 · Data, leakage checks and splits
# Which columns leak the outcome, the cleaning rules (applied by `hotels.prepare`) and the
# time-based splits.

# %%
import pandas as pd
from hotels.config import RAW_FILE, LEAKY_COLUMNS, SUSPECT_COLUMNS
from hotels.download import sha256
from hotels.prepare import clean, arrival_dates
from hotels import plots

raw = pd.read_csv(RAW_FILE)
print(RAW_FILE.name, raw.shape, sha256(RAW_FILE)[:12])
raw["arrival"] = arrival_dates(raw)
print("arrivals", raw["arrival"].min().date(), "to", raw["arrival"].max().date())
print("cancellation rate", round(raw["is_canceled"].mean(), 3))

# %% [markdown]
# ## The label
# `is_canceled` = 1 exactly when `reservation_status` is Canceled or No-Show, so that column and
# its date are the label in another form.

# %%
pd.crosstab(raw["reservation_status"], raw["is_canceled"])

# %% [markdown]
# ## Columns that look recorded after the outcome
# A booking-time input should not separate the classes almost perfectly.

# %%
checks = {
    "required_car_parking_spaces > 0": raw["required_car_parking_spaces"] > 0,
    "country == PRT": raw["country"] == "PRT",
    "booking_changes > 0": raw["booking_changes"] > 0,
    "assigned_room_type != reserved_room_type": raw["assigned_room_type"] != raw["reserved_room_type"],
    "deposit_type == Non Refund": raw["deposit_type"] == "Non Refund",
}
pd.DataFrame({name: {"rows": int(m.sum()), "cancel rate if true": raw.loc[m, "is_canceled"].mean(),
                     "cancel rate if false": raw.loc[~m, "is_canceled"].mean()}
              for name, m in checks.items()}).T.round(3)

# %% [markdown]
# - **Parking spaces > 0 → 0% cancelled:** recorded at arrival. Dropped.
# - **Assigned room ≠ reserved → 5% cancelled:** assigned at check-in. Dropped.
# - **Country = Portugal → 57% vs 24%:** hotels often record country only at check-in
#   (Antonio, de Almeida & Nunes, 2019). Dropped.
# - **Booking changes:** can change up to arrival. Dropped.
# - **Non-refundable deposit → 99% cancelled:** known at booking, so kept (TECHNICAL.md §9).

# %%
print("leaky (always dropped):", LEAKY_COLUMNS)
print("suspect (dropped):", SUSPECT_COLUMNS)

# %% [markdown]
# ## Cleaning and splits

# %%
df, counts = clean(raw.drop(columns="arrival"))
print(counts)
print("exact duplicate rows in raw:", int(raw.drop(columns="arrival").duplicated().sum()))
df.groupby(["split", "hotel"])["is_canceled"].agg(bookings="size", cancel_rate="mean").round(3)

# %% [markdown]
# The resort hotel's cancellation rate rises from 25% (training year) to 31% (2017), a shift a
# model trained on the past will partly miss.

# %%
m = (df.assign(month=df["arrival_date"].dt.to_period("M").dt.to_timestamp())
       .groupby(["hotel", "month"])["is_canceled"].mean().unstack(0))

def draw(ax, c):
    ax.plot(m.index, m["City Hotel"], color=c["model"], label="City hotel")
    ax.plot(m.index, m["Resort Hotel"], color=c["rule"], label="Resort hotel")
    for d, lab in [("2016-07-01", "validation →"), ("2017-01-01", "test →")]:
        ax.axvline(pd.Timestamp(d), color=c["neutral"], lw=1, ls="--")
        ax.text(pd.Timestamp(d), 0.02, " " + lab, color=c["muted"], fontsize=9)
    ax.set_ylim(0, 0.7); ax.set_ylabel("Share of bookings cancelled")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(loc="upper left", ncols=2)
    ax.set_title("Cancellation rate by arrival month", loc="left", fontsize=11)

plots.save(draw, "cancel_rate_by_month")
