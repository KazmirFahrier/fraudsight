# FraudSight

**An end-to-end fraud-detection project engineered to demonstrate every competency of a senior data-science / AI-content-specialist role** — leakage-safe feature engineering, correct cross-validation, class-imbalance handling, Bayesian hyperparameter optimization, deep learning in **both** PyTorch and TensorFlow, statistical inference, light Spark, and MLOps — with an **AI-code-audit** track at its center.

> Designed as a portfolio case study: each `src` module maps to a concrete project phase, from leakage-safe features through deployment, monitoring, and AI-code audit.

## Why this repo exists

The hard part of production ML is not fitting a model — it is avoiding the silent failure modes that inflate offline metrics and collapse in production. This repo is organized around catching five families of them:

1. **Data leakage** — target leakage, train/test contamination, resampling before splitting, non-point-in-time features.
2. **Overfitting** — tuning on a fixed validation set, no early stopping, reporting inner-loop CV scores.
3. **Class-imbalance mishandling** — accuracy as a metric, default 0.5 threshold, resampling the test set.
4. **Invalid statistical conclusions** — point estimates with no interval, confidence vs credible confusion, uncalibrated probabilities.
5. **Reproducibility / engineering** — unseeded randomness, train/serve skew, serializing a model without its preprocessing.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                 # leakage, metric, training, SQL and API tests
```

The versions in `requirements.txt` are pinned (Python 3.11) because the numbers below
depend on them.

## Run the whole pipeline (no download needed)

The project ships with a synthetic, time-ordered, heavily imbalanced transaction
generator, so the end-to-end pipeline runs out of the box. If you drop the real
Kaggle `creditcard.csv` into `data/`, it is used automatically instead.

```bash
python -m src.train          # data -> features -> temporal split -> walk-forward choice -> report + artifact
python -m src.train --synthetic   # ignore creditcard.csv even if it is there
python -m src.train_torch    # same features, PyTorch MLP (needs torch)
```

`src.train` writes `models/fraudsight_pipeline.joblib` (preprocessing, model, feature list
and threshold in one file), `reports/evaluation_report.md` and `reports/test_scores.csv`.
The model and the threshold are chosen on walk-forward scores inside the training period;
the test set is only used to report.

### Latest results (synthetic data, held-out temporal test)

| Model | PR-AUC | 95% bootstrap CI |
|---|---|---|
| Logistic (balanced) | 0.117 | [0.078, 0.179] |
| HistGradientBoosting | 0.152 | [0.111, 0.213] |
| PyTorch MLP | 0.160 | [0.106, 0.237] |
| Always-negative baseline | 0.008 | — |

The intervals overlap, and a paired bootstrap of GBM minus logistic gives +0.035
[-0.019, +0.087], so this test set does not settle which model is better.

At the cost-based threshold (missed fraud = 500, false block = 5) the GBM flags 5.2% of
payments and catches 68% of the fraud. That costs 17,330, against 45,500 for approving
everything. The one-line rule "flag the largest 5% of amounts" costs 17,035, so on this
data the model ranks payments better than the rule but does not save more money.
Numbers are illustrative on synthetic data — the *leakage-safe methodology* is what
transfers to real data.

### Results on the real Kaggle file (last 20% of rows, about 8 hours, 75 frauds)

| Model | PR-AUC | 95% bootstrap CI |
|---|---|---|
| Logistic (balanced) | 0.770 | [0.660, 0.861] |
| HistGradientBoosting | 0.787 | [0.696, 0.866] |
| Always-negative baseline | 0.001 | — |

Here the GBM flags 0.5% of payments, catches 84% of the fraud and costs 7,015, against
37,500 for approving everything. The two models are again too close to separate
(+0.016 [-0.033, +0.087]).

**Anomaly detectors (Phase 4, synthetic data):** PCA reconstruction-error PR-AUC 0.033 and
autoencoder 0.019. They are fitted on legitimate payments only, which uses the labels once
to pick those rows. Both beat the 0.008 base rate, but sit below the supervised models and
below simply sorting by amount (0.105).

```bash
python -m src.tune       # Optuna TPE vs random search, PR-AUC under temporal CV
python -m src.anomaly    # PCA + autoencoder reconstruction-error detectors
```

**Big-data & MLOps (Phases 8-9):**

```bash
SPARK_LOCAL_IP=127.0.0.1 python -m src.spark_features   # Spark window features == pandas, row by row; MLlib GBT
python -m src.track                                     # MLflow: log params/metrics/artifact
python -m src.train --synthetic                         # the API needs a model trained on the synthetic data
uvicorn src.serve:app --reload                          # FastAPI /predict: raw payment in, score out
pytest tests/test_monitor.py                            # PSI drift-metric tests
```

Phase 8 checks, payment by payment on a 4,000-row sample, that the Spark
`rangeBetween(-86400, -1)` window gives the same prior counts and spend as the tested
pandas code. Phase 9 serves the saved model: the API takes the raw payment and the card's
history and builds the features with the training code, so the two cannot drift apart. The
returned `score` ranks payments and is not a probability. Input drift is measured with PSI;
see `reports/monitoring_runbook.md` for the retraining policy.

## Layout

```
fraudsight/
├── README.md
├── requirements.txt
├── data/                 # dataset lives here (gitignored); see data/README.md
├── sql/features.sql      # point-in-time feature engineering (DuckDB)
├── R/inference.R         # bootstrap CI, paired model test, calibration (R)
├── src/
│   ├── seed.py           # reproducibility helper
│   ├── data.py           # synthetic generator + real Kaggle loader
│   ├── features.py       # leakage-safe, point-in-time feature pipeline
│   ├── cv.py             # temporal + nested cross-validation helpers
│   ├── train.py          # end-to-end training -> artifact + report
│   ├── train_torch.py    # end-to-end PyTorch training (Phase 6a)
│   ├── models_torch.py   # PyTorch MLP definition
│   ├── models_tf.py      # TensorFlow/Keras MLP definition (Phase 6b)
│   ├── evaluate.py       # PR-AUC, bootstrap CIs, cost-based threshold
│   ├── anomaly.py        # PCA + autoencoder anomaly detection (Phase 4)
│   ├── tune.py           # Optuna Bayesian HPO vs random search (Phase 5)
│   ├── spark_features.py # PySpark window features + MLlib GBT (Phase 8)
│   ├── track.py          # MLflow experiment tracking (Phase 9)
│   ├── serve.py          # FastAPI scoring endpoint (Phase 9)
│   └── monitor.py        # PSI drift monitoring (Phase 9)
├── models/               # saved pipeline artifact (gitignored)
├── tests/
│   ├── test_no_leakage.py
│   ├── test_metrics.py
│   ├── test_monitor.py
│   ├── test_train.py            # real columns used, no choice depends on test labels
│   ├── test_sql_matches_pandas.py
│   └── test_serve.py
├── notebooks/            # one per project phase; 00, 01, 03, 07 and 10 are placeholders
├── reports/              # auto-generated evaluation report + audit log
└── .github/workflows/ci.yml
```

## Phase → file map

| Phase | Topic | Code |
|------|-------|------|
| 1 | Leakage-safe features (SQL/pandas) | `sql/features.sql`, `src/features.py` |
| 2 | Metrics under imbalance | `src/evaluate.py`, `src/train.py` |
| 3 | Temporal + nested CV | `src/cv.py`, `src/train.py` |
| 4 | Dimensionality reduction + anomaly detection | `src/anomaly.py`, `notebooks/04_dimensionality_reduction.ipynb` |
| 5 | Bayesian HPO (Optuna) | `src/tune.py`, `notebooks/05_bayesian_hpo.ipynb` |
| 6 | Deep learning (PyTorch + TF) | `src/train_torch.py`, `src/models_torch.py`, `src/models_tf.py` |
| 7 | Statistical inference (Bayesian part planned, not written) | `src/evaluate.py`, `R/inference.R` |
| 8 | PySpark features + MLlib | `src/spark_features.py`, `notebooks/08_spark.ipynb` |
| 9 | MLOps: tracking, serving, drift, CI | `src/track.py`, `src/serve.py`, `src/monitor.py`, `reports/monitoring_runbook.md`, `.github/workflows/ci.yml` |
| 10 | AI-code-audit capstone (template and one worked example) | `reports/audit_log.md` |

## License

MIT © 2026 Kazmir Fahrier
