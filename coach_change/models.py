"""The four compared models, their hyper-parameter grids, and two naive baselines."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def grid(**values) -> list[dict]:
    keys = list(values)
    return [dict(zip(keys, combo)) for combo in product(*values.values())]


def pipeline(classifier, scale: bool) -> Pipeline:
    """Imputation (+ missing indicators) and scaling are fitted on training rows only."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("scaler", StandardScaler() if scale else "passthrough"),
        ("classifier", classifier),
    ])


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    build: Callable[[dict], Pipeline]
    grid: list[dict] = field(default_factory=lambda: [{}])


MODELS = {
    spec.key: spec for spec in [
        ModelSpec(
            "logistic_regression", "Logistic Regression",
            lambda p: pipeline(LogisticRegression(C=p["C"], class_weight="balanced", max_iter=5000), scale=True),
            grid(C=[0.003, 0.01, 0.03, 0.1, 0.3, 1.0]),
        ),
        ModelSpec(
            "random_forest", "Random Forest",
            lambda p: pipeline(RandomForestClassifier(
                n_estimators=300, max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                max_features="sqrt", class_weight="balanced_subsample", random_state=42, n_jobs=1,
            ), scale=False),
            grid(max_depth=[3, 6, None], min_samples_leaf=[5, 20]),
        ),
        ModelSpec(
            "gradient_boosting", "Gradient Boosting",
            lambda p: pipeline(HistGradientBoostingClassifier(
                learning_rate=p["learning_rate"], max_depth=p["max_depth"], max_iter=p["max_iter"],
                min_samples_leaf=20, l2_regularization=1.0, class_weight="balanced", random_state=42,
            ), scale=False),
            grid(learning_rate=[0.03, 0.1], max_depth=[2, 3], max_iter=[100, 250]),
        ),
        ModelSpec(
            "svm", "SVM (RBF kernel)",
            lambda p: pipeline(SVC(
                C=p["C"], gamma=p["gamma"], kernel="rbf", class_weight="balanced",
                probability=True, random_state=42,
            ), scale=True),
            grid(C=[0.1, 0.3, 1.0, 3.0], gamma=["scale", 0.01]),
        ),
    ]
}

# Baselines need no training: they turn one rule into a risk score.
BASELINES = {
    "no_change": ("Baseline: nobody changes", lambda frame: np.zeros(len(frame))),
    "worst_teams": ("Baseline: worst previous season", lambda frame: -frame["prev_points_z"].fillna(0).to_numpy()),
}


def describe(params: dict) -> str:
    return ", ".join(f"{key}={value}" for key, value in params.items()) or "-"


def predict_scores(model: Pipeline, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    return model.predict_proba(frame[features])[:, 1]
