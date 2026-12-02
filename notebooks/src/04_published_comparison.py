# %% [markdown]
# # 04 · Why published scores on this dataset are higher (exploratory, after the test)
# Run after the headline was fixed, to compare with published work. Nothing here changes the
# chosen model or the headline. The same pipeline is rerun under the two shortcuts common in
# analyses of this data: keeping the columns recorded after the outcome, and splitting at random.
#
# Reference point: Antonio, de Almeida & Nunes (2019), *Cornell Hospitality Quarterly*,
# https://doi.org/10.1177/1938965519851466 — XGBoost on richer, point-in-time hotel-system data
# from 8 hotels, test on bookings ending after Aug 2017. Test ROC-AUC (their Table 4): city hotel
# C1 0.86–0.93, resort R1 0.82–0.88, median across 8 hotels 0.78.

# %%
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, average_precision_score
from sklearn.model_selection import train_test_split
from hotels.config import RAW_FILE, RESULTS, CATEGORICAL, NUMERIC, SEED
from hotels.prepare import clean
from hotels.models import LogReg, GBM

raw = pd.read_csv(RAW_FILE)
df, _ = clean(raw)
# re-attach the dropped columns to the cleaned rows (same filter as prepare.clean)
kept = raw[(raw.adults + raw.children.fillna(0) + raw.babies > 0) & (raw.adr >= 0) & (raw.adr <= 1000)].reset_index(drop=True)
assert len(kept) == len(df) and (kept.lead_time.values == df.lead_time.values).all()
for c in ["country", "assigned_room_type"]:
    df[c] = kept[c].fillna("none").astype(str)
for c in ["required_car_parking_spaces", "booking_changes"]:
    df[c] = kept[c]
clean_feats = (CATEGORICAL, NUMERIC)
leaky_feats = (CATEGORICAL + ["country", "assigned_room_type"],
               NUMERIC + ["required_car_parking_spaces", "booking_changes"])

# %%
rows = []
for feats_name, feats in [("dropped", clean_feats), ("kept", leaky_feats)]:
    for split in ["time (test 2017)", "random 75/25"]:
        if split.startswith("time"):
            tr, ts = df[df.split.isin(["train", "valid"])], df[df.split == "test"]
        else:
            tr, ts = train_test_split(df, test_size=0.25, random_state=SEED, stratify=df.is_canceled)
        for name, m in [("logistic regression", LogReg(0.1, features=feats)),
                        ("LightGBM", GBM(num_leaves=63, n_estimators=600, features=feats))]:
            p = m.fit(tr).predict(ts)
            rows.append({"leaky_columns": feats_name, "split": split, "model": name,
                         "roc_auc": roc_auc_score(ts.is_canceled, p),
                         "accuracy": accuracy_score(ts.is_canceled, p > 0.5),
                         "pr_auc": average_precision_score(ts.is_canceled, p)})
comp = pd.DataFrame(rows)
comp.to_csv(RESULTS / "published_comparison.csv", index=False)
comp.round(3)

# %% [markdown]
# The first two rows are the published setup and must match notebook 03 for logistic regression.

# %%
import json
m = json.loads((RESULTS / "metrics.json").read_text())
assert abs(comp.iloc[0]["pr_auc"] - m["headline"]["model"]["pr_auc"]) < 1e-9
print("matches notebook 03")
