"""End-to-end checks of the training path: real columns are used, and no choice
(model or threshold) depends on the test labels."""
import numpy as np
import pytest
from src.cv import nested_cv_score
from src.data import make_synthetic
from src.evaluate import cost_at_threshold, paired_bootstrap_diff, threshold_from_cost
from src.train import FEATURES, engineer, feature_columns, temporal_split, train_and_evaluate


@pytest.fixture(scope="module")
def df():
    return engineer(make_synthetic(n=12_000, n_cards=600, fraud_rate=0.02, seed=1))


@pytest.fixture(scope="module")
def out(df):
    return train_and_evaluate(df, n_boot=50)


def test_beats_guessing_by_a_clear_margin(out):
    r = out["results"]
    assert r["gbm"]["pr_auc"] > 3 * r["baseline_always_negative"]["pr_auc"]


def test_choices_do_not_depend_on_test_labels(df, out):
    flipped = df.copy()
    _, test = temporal_split(flipped)
    flipped.loc[test.index, "is_fraud"] = np.random.default_rng(0).permutation(test["is_fraud"].to_numpy())
    other = train_and_evaluate(flipped, n_boot=50)
    assert other["results"]["gbm"]["pr_auc"] != out["results"]["gbm"]["pr_auc"]
    for key in ("model", "threshold"):
        assert other["results"]["operating_point"][key] == out["results"]["operating_point"][key]


def test_kaggle_columns_reach_the_model(df):
    real = df.copy()
    rng = np.random.default_rng(0)
    for i in range(1, 29):
        real[f"V{i}"] = rng.normal(size=len(real))
    real["V14"] -= 5 * real["is_fraud"]              # a strong signal, as in the real file
    real["Time"] = 0.0
    assert feature_columns(real) == FEATURES + [f"V{i}" for i in range(1, 29)]
    out = train_and_evaluate(real, n_boot=50)
    assert out["artifact"]["features"] == feature_columns(real)
    assert out["results"]["gbm"]["pr_auc"] > 0.8
    assert out["results"]["meta"]["unused_columns"] == ["Time"]


def test_threshold_can_flag_nobody():
    assert threshold_from_cost([0, 0, 0], [0.1, 0.2, 0.3], c_fn=500, c_fp=5) == (np.inf, 0.0)


def test_cost_at_threshold_matches_the_search():
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 500), rng.random(500).round(2)
    t, cost = threshold_from_cost(y, s, c_fn=3, c_fp=2)
    assert cost == cost_at_threshold(y, s, t, c_fn=3, c_fp=2)
    assert cost == min(cost_at_threshold(y, s, c, 3, 2) for c in [*np.unique(s), np.inf])


def test_paired_bootstrap_of_a_model_with_itself_is_zero():
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 200), rng.random(200)
    assert paired_bootstrap_diff(y, s, s, n_boot=20) == (0.0, 0.0, 0.0)


def test_nested_cv_never_trains_on_the_future():
    from sklearn.base import BaseEstimator, ClassifierMixin

    class Spy(ClassifierMixin, BaseEstimator):
        def __init__(self, a=1):
            self.a = a

        def fit(self, X, y):
            self.classes_, self.last_ = np.array([0, 1]), X[:, 0].max()
            return self

        def predict_proba(self, X):
            assert X[:, 0].min() > self.last_
            return np.column_stack([1 - X[:, 1], X[:, 1]])

    X = np.column_stack([np.arange(400), np.random.default_rng(0).random(400)])
    y = np.tile([0, 1], 200)
    assert len(nested_cv_score(Spy(), {"a": [1, 2]}, X, y)) == 5
