import numpy as np
import pytest

from privileged_information.svm import LupiPegasosSVM, PegasosSVM


@pytest.fixture
def separable():
    rng = np.random.default_rng(0)
    y = np.repeat([-1, 1], 100)
    X = rng.normal(size=(200, 3)) + 2 * y[:, None] * np.array([1, 1, 0])
    return X, y


def test_standard_machine_separates_two_groups(separable):
    X, y = separable
    scores = PegasosSVM(epochs=5, lambda_w=0.01).fit(X, y).decision_function(X)
    assert np.mean(np.sign(scores) == y) > 0.97


def test_lupi_machine_predicts_without_privileged_features(separable):
    X, y = separable
    model = LupiPegasosSVM(epochs=5, lambda_w=0.01, lambda_star=0.01).fit(X, X[:, :1] * 0.1, y)
    assert model.decision_function(X).shape == (200,)
    assert np.mean(np.sign(model.decision_function(X)) == y) > 0.95


def test_empty_privileged_information_changes_nothing(separable):
    X, y = separable
    settings = {"epochs": 3, "lambda_w": 0.01, "random_state": 7}
    standard = PegasosSVM(**settings).fit(X, y)
    lupi = LupiPegasosSVM(**settings).fit(X, np.zeros((200, 2)), y)
    np.testing.assert_array_equal(standard.w, lupi.w)


def test_same_seed_gives_same_model(separable):
    X, y = separable
    first, second = (PegasosSVM(epochs=2, random_state=1).fit(X, y).w for _ in range(2))
    np.testing.assert_array_equal(first, second)
