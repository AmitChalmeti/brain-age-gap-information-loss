"""Model specifications and hyperparameter tuning.

Every model is a Pipeline whose StandardScaler is fit on the training data only.
"""
import warnings

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, RidgeCV
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def model_spec(name: str, seed: int, quick: bool = False):
    """Return (pipeline, param_grid). Scaler is always inside the pipeline."""
    sc = ("sc", StandardScaler())
    if name == "ridge":
        return Pipeline([sc, ("m", RidgeCV(alphas=np.logspace(-3, 5, 40)))]), None
    if name == "enet":
        grid = ({"m__alpha": [1, 10], "m__l1_ratio": [0.5]} if quick else
                {"m__alpha": [0.1, 1, 10, 100], "m__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]})
        return Pipeline([sc, ("m", ElasticNet(max_iter=50000))]), grid
    if name == "rf":
        grid = ({"m__n_estimators": [50], "m__max_depth": [5, None], "m__min_samples_leaf": [5]}
                if quick else
                {"m__n_estimators": [200, 300], "m__max_depth": [3, 5, None],
                 "m__min_samples_leaf": [1, 5]})
        return Pipeline([sc, ("m", RandomForestRegressor(random_state=seed, n_jobs=1))]), grid
    if name == "gb":
        grid = ({"m__n_estimators": [50], "m__max_depth": [2], "m__learning_rate": [0.1]}
                if quick else
                {"m__n_estimators": [100, 200], "m__max_depth": [2, 3],
                 "m__learning_rate": [0.01, 0.05, 0.1]})
        return Pipeline([sc, ("m", GradientBoostingRegressor(random_state=seed))]), grid
    raise ValueError(f"Unknown model {name}")


def fit_tuned(name, X, y, seed, inner_cv, quick):
    """Tune on (X, y) with inner CV if the model has a grid; return fitted pipeline."""
    est, grid = model_spec(name, seed, quick)
    if grid is None:
        return est.fit(X, y)
    gs = GridSearchCV(est, grid, cv=inner_cv, scoring="r2", n_jobs=1, refit=True)
    gs.fit(X, y)
    return gs.best_estimator_
