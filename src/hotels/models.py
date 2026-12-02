"""The no-ML rule and the two models (logistic regression, LightGBM), with one shared interface:
`fit(df)` and `predict(df)` returning the probability of cancellation."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from hotels.config import CATEGORICAL, LABEL, NUMERIC, SEED

# Skewed counts and amounts get log1p before scaling (logistic regression only).
LOG_COLUMNS = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
               "previous_cancellations", "previous_bookings_not_canceled",
               "days_in_waiting_list", "adr"]
MIN_CATEGORY_COUNT = 50   # rarer categories (e.g. small travel agents) are grouped as "other"


# ---------------------------------------------------------------- no-ML rule
def rule_flag(df: pd.DataFrame, lead_days: int) -> np.ndarray:
    """Rule of thumb: non-refundable deposit, a past cancellation, or booked far ahead."""
    return ((df["deposit_type"] == "Non Refund")
            | (df["previous_cancellations"] > 0)
            | (df["lead_time"] > lead_days)).to_numpy()


def rule_score(df: pd.DataFrame, lead_days: int) -> np.ndarray:
    """A ranking version of the rule: number of conditions met, ties broken by lead time."""
    n = ((df["deposit_type"] == "Non Refund").astype(int)
         + (df["previous_cancellations"] > 0).astype(int)
         + (df["lead_time"] > lead_days).astype(int))
    return (n + df["lead_time"].clip(0, 999) / 1000).to_numpy()


# ---------------------------------------------------------------- category vocabulary
class Vocab:
    """Categories seen at least MIN_CATEGORY_COUNT times in training; anything else -> 'other'."""

    def __init__(self, cat=None, num=None):
        self.cat = list(cat or CATEGORICAL)
        self.num = list(num or NUMERIC)

    def fit(self, df):
        self.levels = {}
        for c in self.cat:
            vc = df[c].astype(str).value_counts()
            self.levels[c] = sorted(vc[vc >= MIN_CATEGORY_COUNT].index.tolist()) + ["other"]
        return self

    def transform(self, df):
        out = df[self.cat + self.num].copy()
        for c in self.cat:
            v = out[c].astype(str)
            out[c] = pd.Categorical(v.where(v.isin(self.levels[c]), "other"),
                                    categories=self.levels[c])
        return out

    def unknown(self, df) -> dict:
        """Count of values per column that fall outside the training vocabulary."""
        return {c: int((~df[c].astype(str).isin(self.levels[c])).sum()) for c in self.cat}


# ---------------------------------------------------------------- models
class LogReg:
    name = "logistic regression"

    def __init__(self, C=1.0, features=None):
        self.C = C
        self.features = features   # (categorical, numeric) lists; default: config.FEATURES

    def fit(self, df):
        self.vocab = Vocab(*(self.features or (None, None))).fit(df)
        log = [c for c in LOG_COLUMNS if c in self.vocab.num]
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), self.vocab.cat),
            ("log", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()), log),
            ("num", StandardScaler(), [c for c in self.vocab.num if c not in log]),
        ])
        self.pipe = make_pipeline(pre, LogisticRegression(C=self.C, max_iter=2000))
        self.pipe.fit(self.vocab.transform(df), df[LABEL])
        return self

    def predict(self, df):
        return self.pipe.predict_proba(self.vocab.transform(df))[:, 1]

    def coefficients(self) -> pd.Series:
        names = self.pipe[0].get_feature_names_out()
        return pd.Series(self.pipe[-1].coef_[0], index=names).sort_values()


class GBM:
    name = "LightGBM"

    def __init__(self, num_leaves=31, learning_rate=0.05, n_estimators=400, min_child_samples=50,
                 features=None):
        self.features = features
        self.params = dict(num_leaves=num_leaves, learning_rate=learning_rate,
                           n_estimators=n_estimators, min_child_samples=min_child_samples,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           random_state=SEED, verbose=-1)

    def fit(self, df, valid=None):
        import lightgbm as lgb
        self.vocab = Vocab(*(self.features or (None, None))).fit(df)
        self.model = lgb.LGBMClassifier(**self.params)
        kw = {}
        if valid is not None:   # early stopping on the validation set (model choice only)
            kw = dict(eval_X=(self.vocab.transform(valid),), eval_y=(valid[LABEL],),
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        self.model.fit(self.vocab.transform(df), df[LABEL], **kw)
        if valid is not None:
            self.best_iteration = self.model.best_iteration_
        return self

    def predict(self, df):
        return self.model.predict_proba(self.vocab.transform(df))[:, 1]
