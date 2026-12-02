"""The published test-period headline must come out of the committed code and data."""
import json

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from hotels.config import RESULTS
from hotels.models import rule_score
from hotels.train import fit_final


def test_headline_reproduces(real):
    metrics = RESULTS / "metrics.json"
    if not metrics.exists():
        pytest.skip("run notebook 03 first")
    m = json.loads(metrics.read_text())
    te = real[real.split == "test"]
    p = fit_final(real).predict(te)
    assert average_precision_score(te.is_canceled, p) == pytest.approx(m["headline"]["model"]["pr_auc"], abs=1e-9)
    r = rule_score(te, m["rule_lead_days"])
    assert average_precision_score(te.is_canceled, r) == pytest.approx(m["headline"]["rule"]["pr_auc"], abs=1e-9)
    assert p.sum() == pytest.approx(m["totals"]["model"], rel=1e-9)
