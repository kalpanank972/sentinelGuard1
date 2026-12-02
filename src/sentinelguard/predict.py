
"""Fast scoring + lightweight explanations shared by API and dashboard."""

import json
import time
import joblib
import numpy as np
import pandas as pd
from . import config as C

_bundle = None


def _load():
    """Load the trained model only once."""
    global _bundle

    if _bundle is None:
        _bundle = joblib.load(C.MODEL_PATH)
        _bundle["meta"] = json.loads(C.META_PATH.read_text())

    return _bundle


def _reasons(bundle, Xt, top_k=4):
    """Generate lightweight explanations using model coefficients."""
    model = bundle["model"]
    pre = bundle["pre"]

    names = list(pre.get_feature_names_out())
    values = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)

    coefficients = np.asarray(model.coef_)[0]
    contributions = coefficients * values[0]

    order = np.argsort(-np.abs(contributions))[:top_k]

    return [
        {
            "feature": names[i].replace("num__", "").replace("cat__", ""),
            "impact": round(float(contributions[i]), 4),
            "direction": (
                "raises risk" if contributions[i] > 0
                else "lowers risk"
            ),
        }
        for i in order
    ]


def score_transaction(txn: dict) -> dict:
    t0 = time.perf_counter()

    bundle = _load()

    df = pd.DataFrame([txn])[C.FEATURES]
    Xt = bundle["pre"].transform(df)

    proba = float(bundle["model"].predict_proba(Xt)[0, 1])

    threshold = bundle["meta"]["threshold"]

    risk = int(round(proba * 100))

    decision = (
        "BLOCK" if proba >= threshold
        else "REVIEW" if proba >= threshold * 0.5
        else "APPROVE"
    )

    reasons = _reasons(bundle, Xt)

    return {
        "risk_score": risk,
        "fraud_probability": round(proba, 4),
        "decision": decision,
        "threshold": round(threshold, 4),
        "reasons": reasons,
        "latency_ms": round(
            (time.perf_counter() - t0) * 1000, 2
        ),
    }
