"""Linear support vector machines trained with stochastic sub-gradient steps."""

import numpy as np


class PegasosSVM:
    """The standard Pegasos algorithm. Labels are -1 and +1."""

    def __init__(self, epochs: int = 30, lambda_w: float = 1e-4, random_state: int = 42):
        self.epochs = epochs
        self.lambda_w = lambda_w
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PegasosSVM":
        rng = np.random.RandomState(self.random_state)
        n_samples, n_features = X.shape
        w = np.zeros(n_features)

        for t in range(1, self.epochs * n_samples + 1):
            i = rng.randint(n_samples)
            eta = 1.0 / (self.lambda_w * t)
            violates_margin = y[i] * np.dot(w, X[i]) < 1
            w = (1 - eta * self.lambda_w) * w
            if violates_margin:
                w = w + eta * y[i] * X[i]

        self.w = w
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w


class LupiPegasosSVM:
    """Pegasos with a slack that is predicted from privileged features.

    A second weight vector, ``w_star``, sees the privileged features ``X_star`` and estimates how
    hard each training example is. Examples it considers hard need a smaller margin. Only ``w`` is
    used for predictions, so the privileged features are not needed afterwards.

    This is inspired by SVM+ (Vapnik and Vashist, 2009). It does not solve the original SVM+
    problem.
    """

    def __init__(
        self,
        epochs: int = 30,
        lambda_w: float = 1e-4,
        lambda_star: float = 1e-4,
        random_state: int = 42,
    ):
        self.epochs = epochs
        self.lambda_w = lambda_w
        self.lambda_star = lambda_star
        self.random_state = random_state

    def fit(self, X: np.ndarray, X_star: np.ndarray, y: np.ndarray) -> "LupiPegasosSVM":
        rng = np.random.RandomState(self.random_state)
        n_samples, n_features = X.shape
        w = np.zeros(n_features)
        w_star = np.zeros(X_star.shape[1])

        for t in range(1, self.epochs * n_samples + 1):
            i = rng.randint(n_samples)
            eta = 1.0 / (self.lambda_w * t)
            slack = max(0.0, np.dot(w_star, X_star[i]))
            violates_margin = y[i] * np.dot(w, X[i]) + slack < 1
            w = (1 - eta * self.lambda_w) * w
            w_star = (1 - eta * self.lambda_star) * w_star
            if violates_margin:
                w = w + eta * y[i] * X[i]
                w_star = w_star + eta * X_star[i]

        self.w = w
        self.w_star = w_star
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w
