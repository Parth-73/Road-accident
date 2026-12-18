"""Voting, temperature-scaled voting and leakage-aware stacking."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import log_loss


def temperature(probability, value):
    return softmax(np.log(np.clip(probability, 1e-12, 1)) / value, axis=1)


def fit_temperature(y, probability):
    objective = lambda value: log_loss(y, temperature(probability, value), labels=[0, 1, 2])
    return float(minimize_scalar(objective, bounds=(.15, 8.), method="bounded").x)


@dataclass
class Ensemble:
    models: list
    method: str
    weights: np.ndarray
    temperatures: list
    meta: object = None

    def probabilities(self, x):
        p = np.stack([model.probabilities(x) for model in self.models], axis=1)
        if self.method == "hard":
            return np.eye(3)[p.argmax(axis=2)].mean(axis=1)
        if self.meta is not None:
            return self.meta.predict_proba(p.reshape(len(x), -1))
        if self.method == "calibrated":
            p = np.stack([temperature(p[:, k], t) for k, t in enumerate(self.temperatures)], axis=1)
        return np.average(p, axis=1, weights=self.weights)

