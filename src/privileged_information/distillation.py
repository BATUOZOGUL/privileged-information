"""Knowledge distillation: a teacher with more information provides targets for a student."""

from collections.abc import Callable, Iterable, Mapping

import numpy as np
from xgboost import XGBClassifier, XGBRegressor

from .data import SEED

Split = tuple[np.ndarray, np.ndarray]
Prepare = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


def make_teacher(params: Mapping, **extra) -> XGBClassifier:
    return XGBClassifier(
        **params,
        **extra,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=SEED,
    )


class Student:
    """A small boosted model that can learn from probabilities as well as from labels."""

    def __init__(self, params: Mapping):
        self.model = XGBRegressor(
            **params,
            objective="reg:logistic",
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=SEED,
        )

    def fit(self, X, target: np.ndarray) -> "Student":
        self.model.fit(X, target.astype(float))
        return self

    def predict(self, X) -> np.ndarray:
        return np.clip(self.model.predict(X), 0, 1)


def out_of_fold_teacher(
    params: Mapping, folds: Iterable[Split], prepare: Prepare, y: np.ndarray, **extra
) -> np.ndarray:
    """Teacher probabilities for the training rows, each from a teacher that never saw that row."""
    soft = np.zeros(len(y))
    for train, held_out in folds:
        X_train, X_held_out = prepare(train, held_out)
        teacher = make_teacher(params, **extra).fit(X_train, y[train])
        soft[held_out] = teacher.predict_proba(X_held_out)[:, 1]
    return soft


def kd_target(y: np.ndarray, soft: np.ndarray, alpha: float) -> np.ndarray:
    """Knowledge distillation: a fixed mix of the true label and the teacher's probability."""
    return alpha * y + (1 - alpha) * soft


def tpd_target(y: np.ndarray, soft: np.ndarray) -> np.ndarray:
    """Teacher privileged distillation: follow the teacher only where it is right."""
    is_right = (soft >= 0.5) == (y == 1)
    return np.where(is_right, soft, y)
