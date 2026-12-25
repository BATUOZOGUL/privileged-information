import numpy as np

from privileged_information.distillation import (
    Student,
    kd_target,
    out_of_fold_teacher,
    tpd_target,
)

Y = np.array([1, 1, 0, 0])
SOFT = np.array([0.9, 0.2, 0.1, 0.7])


def test_kd_mixes_label_and_teacher():
    np.testing.assert_allclose(kd_target(Y, SOFT, 0.5), [0.95, 0.6, 0.05, 0.35])
    np.testing.assert_allclose(kd_target(Y, SOFT, 1.0), Y)


def test_tpd_ignores_the_teacher_where_it_is_wrong():
    np.testing.assert_allclose(tpd_target(Y, SOFT), [0.9, 1, 0.1, 0])


def test_teacher_only_judges_rows_it_did_not_train_on():
    X = np.arange(20.0)[:, None]
    y = np.tile([0, 1], 10)
    folds = [(np.arange(10, 20), np.arange(10)), (np.arange(10), np.arange(10, 20))]
    seen = []

    def prepare(train, held_out):
        seen.append(set(train) & set(held_out))
        return X[train], X[held_out]

    soft = out_of_fold_teacher({"n_estimators": 2}, folds, prepare, y, n_jobs=1)
    assert seen == [set(), set()]
    assert soft.shape == (20,)
    assert ((soft > 0) & (soft < 1)).all()


def test_student_accepts_probabilities():
    X = np.arange(40.0)[:, None]
    target = np.linspace(0, 1, 40)
    predicted = Student({"n_estimators": 50, "max_depth": 2}).fit(X, target).predict(X)
    assert np.abs(predicted - target).mean() < 0.1
