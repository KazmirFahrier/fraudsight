"""Phase 9 — model serving with FastAPI.

The caller sends a raw payment and the card's earlier payments. The features are
built here by the same `engineer` function that training uses, so the two cannot
drift apart. The model, its feature list and its threshold are loaded from one file.

Two things the caller must know:
- `history` has to hold ALL earlier payments on the card. `txns_prior_lifetime` is
  counted from it, so sending only the last 24 hours changes the score. In a real
  system the history would come from a feature store, not from the caller.
- Times need a time zone and are converted to UTC before the hour is taken. The
  model's "night" is therefore night in UTC, the clock its training data is read in.

If training found that flagging nobody is cheapest, no score is high enough for a
review. Every payment is then approved, and `threshold` in the answer is null.

Run:  python -m src.train --synthetic && uvicorn src.serve:app --reload
"""
from __future__ import annotations
import math
import os
from datetime import datetime, timezone
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import AwareDatetime, BaseModel, Field
from src.train import ROOT, FEATURES, engineer

app = FastAPI(title="FraudSight")
_artifact = None


def get_artifact() -> dict:
    global _artifact
    if _artifact is None:
        path = ROOT / "models/fraudsight_pipeline.joblib"
        if not path.exists():
            raise RuntimeError("Train first: python -m src.train --synthetic")
        loaded = joblib.load(path)
        if not isinstance(loaded, dict):
            raise RuntimeError("Old model file. Train again: python -m src.train --synthetic")
        if loaded["features"] != FEATURES:
            raise RuntimeError("This model was trained on the Kaggle file, whose columns V1 to V28 "
                               "cannot be built from a payment. Run: python -m src.train --synthetic")
        _artifact = loaded
    return _artifact


def get_threshold() -> float:
    """The threshold saved with the model; override per environment with FRAUD_THRESHOLD.

    `inf` means "flag nobody". NaN is refused, because no score is >= NaN and every
    payment would be approved by accident.
    """
    override = os.environ.get("FRAUD_THRESHOLD")
    threshold = float(override) if override else float(get_artifact()["threshold"])
    if math.isnan(threshold) or threshold == -math.inf:
        raise RuntimeError(f"The threshold cannot be {threshold}. Check FRAUD_THRESHOLD.")
    return threshold


class PastPayment(BaseModel):
    # pandas can only store times from 1677 to 2262, and a sum of enormous amounts
    # overflows. Refuse both here, with a clear error, and not by crashing later.
    ts: AwareDatetime = Field(ge=datetime(1678, 1, 1, tzinfo=timezone.utc),
                              lt=datetime(2262, 1, 1, tzinfo=timezone.utc))
    amount: float = Field(gt=0, le=1e12, allow_inf_nan=False)


class Payment(PastPayment):
    card_id: int
    history: list[PastPayment] = []


def to_features(payment: Payment) -> pd.DataFrame:
    rows = [{"ts": p.ts, "amount": p.amount} for p in payment.history if p.ts < payment.ts]
    rows.append({"ts": payment.ts, "amount": payment.amount})
    df = pd.DataFrame(rows).assign(card_id=payment.card_id)
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_localize(None)
    return engineer(df)[FEATURES].tail(1)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(payment: Payment):
    """`score` ranks payments. It is not a probability: class weights inflate it."""
    score = float(get_artifact()["model"].predict_proba(to_features(payment))[0, 1])
    threshold = get_threshold()
    return {"score": score,
            "decision": "review" if score >= threshold else "approve",
            "threshold": threshold if math.isfinite(threshold) else None}  # JSON has no inf
