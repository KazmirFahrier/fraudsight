"""Phase 5 — Bayesian hyperparameter optimization with Optuna (TPE).

Tunes the HistGradientBoosting fraud model against PR-AUC under TEMPORAL
cross-validation, and contrasts Bayesian (TPE) search with random search at an
equal trial budget. The point: TPE models the objective with a surrogate and
spends trials where expected improvement is highest. Its first 10 trials are
random, so compare budgets well above that.

Run:  python -m src.tune            (requires optuna)
"""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.utils.class_weight import compute_sample_weight

from src.seed import seed_everything
from src.data import get_data
from src.train import engineer, temporal_split, feature_columns
from src.cv import temporal_cv


def _score(params, X, y, n_splits=4):
    scores = []
    for past, later in temporal_cv(n_splits).split(X):
        # class weights come from the fold's own past, never from later rows
        sw = compute_sample_weight("balanced", y[past])
        model = HistGradientBoostingClassifier(random_state=42, **params)
        model.fit(X.iloc[past], y[past], sample_weight=sw)
        scores.append(average_precision_score(y[later], model.predict_proba(X.iloc[later])[:, 1]))
    return float(np.mean(scores))


def _space(trial):
    return {
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "max_iter": trial.suggest_int("max_iter", 100, 600),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 63),
    }


def run(n_trials: int = 30, max_rows: int | None = None):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    seed_everything(42)
    df = engineer(get_data()[0])
    train, _ = temporal_split(df)
    if max_rows:                       # optional cap keeps tuning fast (temporal order preserved)
        train = train.iloc[:max_rows]
    X, y = train[feature_columns(train)], train["is_fraud"].to_numpy()

    def objective(trial):
        return _score(_space(trial), X, y)

    tpe = optuna.create_study(direction="maximize",
                              sampler=optuna.samplers.TPESampler(seed=42))
    tpe.optimize(objective, n_trials=n_trials)

    # TPE draws its first 10 trials at random, so the same seed here would give both
    # searches identical early trials and an artificial tie.
    rnd = optuna.create_study(direction="maximize",
                              sampler=optuna.samplers.RandomSampler(seed=1042))
    rnd.optimize(objective, n_trials=n_trials)

    print(f"Bayesian (TPE)  best CV PR-AUC: {tpe.best_value:.4f}")
    print(f"Random search   best CV PR-AUC: {rnd.best_value:.4f}")
    print(f"TPE best params: {tpe.best_params}")
    return {"tpe_best": tpe.best_value, "random_best": rnd.best_value,
            "best_params": tpe.best_params}


if __name__ == "__main__":
    run()
