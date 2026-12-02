"""Fit the chosen model on all of 2015-16 and save it for `hotels.predict`.

    python -m hotels.train
"""
import pickle
import sys

from hotels.config import CHOSEN_MODEL, MODEL_FILE
from hotels.models import GBM, LogReg
from hotels.prepare import load


def build(spec=CHOSEN_MODEL):
    kind = spec["kind"]
    params = {k: v for k, v in spec.items() if k != "kind"}
    return {"logreg": LogReg, "lightgbm": GBM}[kind](**params)


def fit_final(df=None):
    df = load() if df is None else df
    return build().fit(df[df["split"].isin(["train", "valid"])])


def main() -> int:
    try:
        model = fit_final()
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(model, f)
    print(f"saved {model.name} to {MODEL_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
