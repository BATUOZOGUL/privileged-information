"""The four experiments of the thesis. Every choice is made on training data only."""

from collections.abc import Callable
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from joblib import Parallel, delayed
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    StratifiedKFold,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler

from .data import SEED, load_matches, load_trucks, rank_by_correlation, split_truck_features
from .distillation import Student, kd_target, make_teacher, out_of_fold_teacher, tpd_target
from .svm import LupiPegasosSVM, PegasosSVM

Metric = Callable[[np.ndarray, np.ndarray], float]

N_PRIVILEGED_SENSORS = 15
EPOCHS = [10, 20, 30, 50]
LAMBDAS = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
ALPHAS = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
FEATURE_SHARES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def _signed(y: np.ndarray) -> np.ndarray:
    return np.where(y == 1, 1, -1)


def _best(candidates: list, scores: list[float]):
    return candidates[int(np.argmax(scores))]


def _tune_svms(X, X_star, y, X_val, y_val, metric: Metric, jobs: int) -> tuple[dict, dict]:
    """Return the best settings of the standard and of the LUPI-style machine."""

    def score(params: dict) -> float:
        if "lambda_star" in params:
            model = LupiPegasosSVM(**params, random_state=SEED).fit(X, X_star, _signed(y))
        else:
            model = PegasosSVM(**params, random_state=SEED).fit(X, _signed(y))
        return metric(y_val, model.decision_function(X_val))

    standard = [{"epochs": e, "lambda_w": w} for e, w in product(EPOCHS, LAMBDAS)]
    lupi = [
        {"epochs": e, "lambda_w": w, "lambda_star": s}
        for e, w, s in product(EPOCHS, LAMBDAS, LAMBDAS)
    ]
    scores = Parallel(n_jobs=jobs)(delayed(score)(params) for params in standard + lupi)
    return _best(standard, scores[: len(standard)]), _best(lupi, scores[len(standard) :])


def _compare_svms(X, X_star, y, X_test, y_test, metric: Metric, settings) -> dict:
    standard, lupi = settings
    baseline = PegasosSVM(**standard, random_state=SEED).fit(X, _signed(y))
    privileged = LupiPegasosSVM(**lupi, random_state=SEED).fit(X, X_star, _signed(y))
    return {
        "standard": metric(y_test, baseline.decision_function(X_test)),
        "lupi": metric(y_test, privileged.decision_function(X_test)),
        "standard_settings": standard,
        "lupi_settings": lupi,
    }


def svm_trucks(folder: Path, jobs: int) -> dict:
    data = load_trucks(folder)
    X_in, X_val, y_in, y_val = train_test_split(
        data.X_train, data.y_train, test_size=0.2, stratify=data.y_train, random_state=SEED
    )
    X, X_star, X_eval = split_truck_features(X_in, y_in, X_val, N_PRIVILEGED_SENSORS)
    settings = _tune_svms(X, X_star, y_in, X_eval, y_val, average_precision_score, jobs)

    X, X_star, X_eval = split_truck_features(
        data.X_train, data.y_train, data.X_test, N_PRIVILEGED_SENSORS
    )
    return _compare_svms(
        X, X_star, data.y_train, X_eval, data.y_test, average_precision_score, settings
    )


def svm_matches(folder: Path, jobs: int) -> dict:
    data = load_matches(folder, one_row_per_match=False)

    def scaled(train, evaluation):
        scaler = StandardScaler().fit(data.early[train])
        return (
            scaler.transform(data.early[train]),
            StandardScaler().fit_transform(data.late[train]),
            data.y[train],
            scaler.transform(data.early[evaluation]),
            data.y[evaluation],
        )

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    inner, validation = next(splitter.split(data.train, groups=data.groups[data.train]))
    settings = _tune_svms(*scaled(data.train[inner], data.train[validation]), roc_auc_score, jobs)
    return _compare_svms(*scaled(data.train, data.test), roc_auc_score, settings)


def _cross_validate(make_model, target, folds, prepare, y, metric: Metric) -> float:
    scores = []
    for train, held_out in folds:
        X_train, X_held_out = prepare(train, held_out)
        model = make_model().fit(X_train, target[train])
        predict = getattr(model, "predict_proba", None)
        predicted = predict(X_held_out)[:, 1] if predict else model.predict(X_held_out)
        scores.append(metric(y[held_out], predicted))
    return float(np.mean(scores))


def distillation_trucks(folder: Path, jobs: int) -> dict:
    """Students that may only use part of the sensors, taught by a teacher that sees all of them."""
    data = load_trucks(folder)
    X_raw, y = data.X_train.reset_index(drop=True), data.y_train
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_raw, y))
    imbalance = {"scale_pos_weight": (y == 0).sum() / (y == 1).sum()}

    def prepare(train, held_out):
        imputer = SimpleImputer(strategy="median")
        return imputer.fit_transform(X_raw.iloc[train]), imputer.transform(X_raw.iloc[held_out])

    teachers = [
        {"n_estimators": n, "learning_rate": rate, "max_depth": depth}
        for n, rate, depth in [
            (400, 0.05, 5), (600, 0.05, 5), (500, 0.05, 6),
            (700, 0.05, 6), (500, 0.03, 6), (700, 0.03, 6),
        ]
    ]  # fmt: skip
    students = [
        {"n_estimators": n, "learning_rate": rate, "max_depth": depth}
        for n, rate, depth in [
            (200, 0.05, 3), (300, 0.05, 3), (300, 0.05, 4),
            (400, 0.05, 4), (400, 0.03, 4), (500, 0.03, 4),
        ]
    ]  # fmt: skip

    def cv(make_model, target):
        return _cross_validate(make_model, target, folds, prepare, y, average_precision_score)

    teacher_params = _best(
        teachers, [cv(lambda p=p: make_teacher(p, n_jobs=jobs, **imbalance), y) for p in teachers]
    )
    student_params = _best(students, [cv(lambda p=p: Student(p), y) for p in students])
    soft = out_of_fold_teacher(teacher_params, folds, prepare, y, n_jobs=jobs, **imbalance)
    alpha = _best(
        ALPHAS, [cv(lambda: Student(student_params), kd_target(y, soft, a)) for a in ALPHAS]
    )

    imputer = SimpleImputer(strategy="median").fit(X_raw)
    X_train, X_test = (
        pd.DataFrame(imputer.transform(frame), columns=X_raw.columns)
        for frame in (X_raw, data.X_test)
    )
    teacher = make_teacher(teacher_params, n_jobs=jobs, **imbalance).fit(X_train, y)

    # SMOTE keeps the real rows first and adds the synthetic failures after them.
    X_balanced, y_balanced = SMOTE(random_state=SEED).fit_resample(X_train, y)
    soft_synthetic = teacher.predict_proba(X_balanced.iloc[len(y) :])[:, 1]
    soft_balanced = np.concatenate([soft, soft_synthetic])
    targets = {
        "baseline": y_balanced,
        "kd": kd_target(y_balanced, soft_balanced, alpha),
        "tpd": tpd_target(y_balanced, soft_balanced),
    }

    strongest_first = rank_by_correlation(X_train, y)
    budgets = []
    for order, columns in [("strongest", strongest_first), ("weakest", strongest_first[::-1])]:
        for share in FEATURE_SHARES:
            used = columns[: max(1, int(share * len(columns)))]
            scores = {
                name: average_precision_score(
                    data.y_test,
                    Student(student_params).fit(X_balanced[used], target).predict(X_test[used]),
                )
                for name, target in targets.items()
            }
            budgets.append({"order": order, "share": share, **scores})
    return {
        "teacher": average_precision_score(data.y_test, teacher.predict_proba(X_test)[:, 1]),
        "teacher_settings": teacher_params,
        "student_settings": student_params,
        "alpha": alpha,
        "budgets": budgets,
    }


def distillation_matches(folder: Path, jobs: int) -> dict:
    """A student that sees 40% of a match, taught by a teacher that sees 80% of it."""
    data = load_matches(folder, one_row_per_match=True)
    early, late, y = data.early[data.train], data.late[data.train], data.y[data.train]
    folds = list(GroupKFold(5).split(early, y, data.groups[data.train]))

    def rows_of(X):
        return lambda train, held_out: (X[train], X[held_out])

    teachers = [
        {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.05},
        {"n_estimators": 500, "max_depth": 5, "learning_rate": 0.05},
        {"n_estimators": 500, "max_depth": 6, "learning_rate": 0.05},
        {"n_estimators": 700, "max_depth": 6, "learning_rate": 0.03},
    ]
    students = [
        {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05},
        {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05},
        {"n_estimators": 400, "max_depth": 4, "learning_rate": 0.03},
    ]

    def cv(make_model, target, X):
        return _cross_validate(make_model, target, folds, rows_of(X), y, roc_auc_score)

    teacher_params = _best(
        teachers, [cv(lambda p=p: make_teacher(p, n_jobs=jobs), y, late) for p in teachers]
    )
    student_params = _best(students, [cv(lambda p=p: Student(p), y, early) for p in students])
    soft = out_of_fold_teacher(teacher_params, folds, rows_of(late), y, n_jobs=jobs)
    alpha = _best(
        ALPHAS, [cv(lambda: Student(student_params), kd_target(y, soft, a), early) for a in ALPHAS]
    )

    targets = {"baseline": y, "kd": kd_target(y, soft, alpha), "tpd": tpd_target(y, soft)}
    scores = {
        name: roc_auc_score(
            data.y[data.test],
            Student(student_params).fit(early, target).predict(data.early[data.test]),
        )
        for name, target in targets.items()
    }
    return {
        **scores,
        "teacher_settings": teacher_params,
        "student_settings": student_params,
        "alpha": alpha,
    }


EXPERIMENTS = {
    "svm-trucks": svm_trucks,
    "svm-matches": svm_matches,
    "distillation-trucks": distillation_trucks,
    "distillation-matches": distillation_matches,
}
