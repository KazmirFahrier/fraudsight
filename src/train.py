"""Phase 1-3+7 end-to-end: data -> leakage-safe features -> temporal split ->
model -> honest evaluation -> saved artifact + written report.

Run:  python -m src.train               (Kaggle file if data/creditcard.csv exists)
      python -m src.train --synthetic   (always the synthetic data)
Produces:  models/fraudsight_pipeline.joblib  and  reports/evaluation_report.md

Design guarantees (the things an auditor checks):
- Temporal split: the test set is strictly LATER in time than the train set.
- Preprocessing (impute+scale) is fit on TRAIN ONLY, inside a Pipeline, and
  saved WITH the model, its feature list and its threshold.
- Velocity features are point-in-time (current row excluded).
- Metrics are imbalance-appropriate (PR-AUC) and reported with a bootstrap CI.
- The model and the operating threshold are chosen on walk-forward scores inside the
  training period. The threshold comes from a cost matrix, not the default 0.5.
"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_sample_weight

from src.seed import seed_everything
from src.data import get_data
from src.features import add_point_in_time_features
from src.cv import temporal_cv
from src.evaluate import (bootstrap_pr_auc_ci, cost_at_threshold, paired_bootstrap_diff,
                          threshold_from_cost)
from src.monitor import psi

ROOT = Path(__file__).resolve().parents[1]   # repo root, so paths work from anywhere

FEATURES = ["amount", "log_amount", "hour", "spend_prior", "count_prior",
            "txns_prior_lifetime"]

COST_MISSED_FRAUD = 500
COST_FALSE_BLOCK = 5


def feature_columns(df: pd.DataFrame) -> list[str]:
    """The six engineered columns, plus V1..V28 when the data has them (Kaggle)."""
    return FEATURES + [c for c in df.columns if re.fullmatch(r"V\d+", c)]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = add_point_in_time_features(df, window="24h").sort_values("ts").reset_index(drop=True)
    df["log_amount"] = np.log1p(df["amount"])
    df["hour"] = df["ts"].dt.hour
    # point-in-time-safe lifetime velocity: counts only strictly-prior rows
    df["txns_prior_lifetime"] = df.groupby("card_id").cumcount()
    return df


def temporal_split(df: pd.DataFrame, frac_train: float = 0.8):
    cut = int(len(df) * frac_train)
    return df.iloc[:cut], df.iloc[cut:]


def build_model(kind: str = "gbm", features: list[str] = FEATURES) -> Pipeline:
    pre = ColumnTransformer([("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), list(features))])
    if kind == "logistic":
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    else:
        clf = HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.08, max_iter=300,
            l2_regularization=1.0, random_state=42)
    return Pipeline([("pre", pre), ("clf", clf)])


def fit_model(kind: str, X: pd.DataFrame, y: np.ndarray) -> Pipeline:
    """Fit one model with balanced class weights computed from the rows it trains on."""
    model = build_model(kind, list(X.columns))
    if kind == "gbm":
        return model.fit(X, y, clf__sample_weight=compute_sample_weight("balanced", y))
    return model.fit(X, y)


def walk_forward_scores(kind: str, X: pd.DataFrame, y: np.ndarray, n_splits: int = 5):
    """Out-of-time scores inside the training period: fit on the past, score the next block."""
    labels, scores = [], []
    for past, later in temporal_cv(n_splits).split(X):
        model = fit_model(kind, X.iloc[past], y[past])
        scores.append(model.predict_proba(X.iloc[later])[:, 1])
        labels.append(y[later])
    return np.concatenate(labels), np.concatenate(scores)


def train_and_evaluate(df: pd.DataFrame, n_boot: int = 1000) -> dict:
    """Fit, choose and score. Every choice (model, threshold) uses training rows only;
    the test rows are used once, to report."""
    train, test = temporal_split(df)
    if train["ts"].max() > test["ts"].min():
        raise ValueError("temporal leak: train overlaps test in time")

    cols = feature_columns(df)
    Xtr, ytr = train[cols], train["is_fraud"].to_numpy()
    Xte, yte = test[cols], test["is_fraud"].to_numpy()

    results, fitted, scores, past = {}, {}, {}, {}
    for kind in ["logistic", "gbm"]:
        fitted[kind] = fit_model(kind, Xtr, ytr)
        scores[kind] = fitted[kind].predict_proba(Xte)[:, 1]
        _, lo, hi = bootstrap_pr_auc_ci(yte, scores[kind], n_boot=n_boot)
        past[kind] = walk_forward_scores(kind, Xtr, ytr)
        results[kind] = {"pr_auc": float(average_precision_score(yte, scores[kind])),
                         "pr_auc_ci": [lo, hi],
                         "walk_forward_pr_auc": float(average_precision_score(*past[kind]))}

    # trivial baseline for context (always-negative == base rate PR-AUC)
    base_rate = float(yte.mean())
    results["baseline_always_negative"] = {"pr_auc": base_rate}

    # is one model really better? paired, on the same resamples of the test set
    diff, lo, hi = paired_bootstrap_diff(yte, scores["gbm"], scores["logistic"], n_boot=n_boot)
    results["gbm_minus_logistic"] = {"pr_auc_diff": diff, "ci": [lo, hi]}

    # choose the model and its threshold on walk-forward scores from the training period
    best = max(fitted, key=lambda k: results[k]["walk_forward_pr_auc"])
    t, _ = threshold_from_cost(*past[best], c_fn=COST_MISSED_FRAUD, c_fp=COST_FALSE_BLOCK)
    pred = (scores[best] >= t).astype(int)

    def cost(score, threshold):
        return cost_at_threshold(yte, score, threshold, COST_MISSED_FRAUD, COST_FALSE_BLOCK)

    results["operating_point"] = {
        "model": best, "threshold": round(t, 4),
        "precision": round(float(precision_score(yte, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(yte, pred, zero_division=0)), 4),
        "flagged_share": round(float(pred.mean()), 4),
        "cost": cost(scores[best], t),
        "cost_approve_everything": cost(scores[best], np.inf),
        "cost_largest_5pct_rule": cost(test["amount"], train["amount"].quantile(0.95)),
    }
    drift = {c: psi(train[c], test[c]) for c in cols}
    worst = max(drift, key=drift.get)
    results["largest_drift"] = {"feature": worst, "psi": round(drift[worst], 3)}
    known = set(cols) | {"card_id", "ts", "is_fraud"}
    results["meta"] = {
        "n_train": len(train), "n_test": len(test),
        "train_fraud_rate": round(float(ytr.mean()), 5),
        "test_fraud_rate": round(base_rate, 5),
        "n_features": len(cols),
        "unused_columns": [c for c in df.columns if c not in known],
    }
    # the threshold and the feature list travel with the model, so serving cannot disagree
    artifact = {"model": fitted[best], "features": cols, "threshold": t}
    test_scores = pd.DataFrame({"y": yte, "score_a": scores["gbm"], "score_b": scores["logistic"]})
    return {"results": results, "artifact": artifact, "test_scores": test_scores}


def main(prefer_real: bool = True) -> dict:
    seed_everything(42)
    raw, source = get_data(prefer_real=prefer_real)
    out = train_and_evaluate(engineer(raw))
    results = out["results"]
    results["meta"]["data_source"] = source

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    joblib.dump({**out["artifact"], "data_source": source},
                ROOT / "models/fraudsight_pipeline.joblib")
    out["test_scores"].to_csv(ROOT / "reports/test_scores.csv", index=False)  # for R/inference.R
    write_report(results)
    print(json.dumps(results, indent=2))
    return results


def write_report(r: dict) -> None:
    m = r["meta"]; op = r["operating_point"]
    diff = r["gbm_minus_logistic"]; drift = r["largest_drift"]
    settled = diff["ci"][0] > 0 or diff["ci"][1] < 0
    unused = ", ".join(m["unused_columns"]) or "none"
    threshold = (f"**{op['threshold']}** (not the default 0.5)" if np.isfinite(op["threshold"])
                 else "**none**, because flagging nobody is cheapest")
    lines = [
        "# Evaluation report (auto-generated by src/train.py)",
        "",
        f"**Data source:** {m['data_source']}  ",
        f"**Train / test:** {m['n_train']:,} / {m['n_test']:,} transactions "
        f"(temporal split — test is strictly later in time)  ",
        f"**Fraud rate:** train {m['train_fraud_rate']:.3%}, test {m['test_fraud_rate']:.3%}  ",
        f"**Features:** {m['n_features']} used; columns in the data that are not used: {unused}",
        "",
        "## Headline metrics (held-out temporal test)",
        "",
        "| Model | PR-AUC | 95% bootstrap CI |",
        "|---|---|---|",
    ]
    for k in ["logistic", "gbm"]:
        ci = r[k]["pr_auc_ci"]
        lines.append(f"| {k} | {r[k]['pr_auc']:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] |")
    lines += [
        f"| always-negative baseline | {r['baseline_always_negative']['pr_auc']:.3f} | — |",
        "",
        "PR-AUC is the primary metric because the positive class is tiny; accuracy "
        "would exceed 99% for a model that never predicts fraud and is therefore "
        "meaningless here. Each interval is a 1,000-sample percentile bootstrap.",
        "",
        f"**Is the GBM better than logistic regression?** Paired bootstrap on the same test "
        f"set: {diff['pr_auc_diff']:+.3f} [{diff['ci'][0]:+.3f}, {diff['ci'][1]:+.3f}]. "
        + ("The interval excludes 0." if settled else "The interval contains 0, so this is not settled."),
        "",
        "## Operating point (cost-based threshold)",
        "",
        f"Model (**{op['model']}**) and threshold chosen on walk-forward scores inside the "
        f"training period, with cost(missed fraud)={COST_MISSED_FRAUD}, "
        f"cost(false block)={COST_FALSE_BLOCK}. The test set was not used to choose:",
        "",
        f"- Threshold: {threshold}",
        f"- Precision: **{op['precision']:.3f}**, Recall: **{op['recall']:.3f}**, "
        f"flagged: **{op['flagged_share']:.1%}** of payments",
        f"- Cost on test: **{op['cost']:,.0f}**",
        f"- For comparison, approving everything costs {op['cost_approve_everything']:,.0f} and "
        f"the one-line rule \"flag the largest 5% of amounts\" costs "
        f"{op['cost_largest_5pct_rule']:,.0f}",
        "",
        "## Limitations",
        "",
        ("- Synthetic data — absolute numbers are illustrative; the *methodology* is what "
         "transfers." if m["data_source"] == "synthetic" else
         "- The Kaggle file covers two days, so the test period is only its last hours."),
        "- Scores are not probabilities: training with balanced class weights inflates "
        "them. Rank and threshold with them, or calibrate first.",
        f"- Largest input drift between train and test: `{drift['feature']}`, PSI "
        f"{drift['psi']:.2f} (above 0.25 counts as a major shift). `txns_prior_lifetime` "
        "only ever grows, so it drifts by construction.",
        "- No concept-drift handling yet; add rolling PR-AUC monitoring (Phase 9).",
        "- Seed variance is not reported; the intervals cover the test sample only.",
    ]
    (ROOT / "reports/evaluation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(prefer_real="--synthetic" not in sys.argv[1:])
