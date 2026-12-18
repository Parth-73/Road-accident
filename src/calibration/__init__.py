"""Multiclass calibration, uncertainty and split conformal utilities."""
from dataclasses import dataclass
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from src.ensembles import fit_temperature, temperature


def measure_calibration(y, p, bins):
    """Compute top-label and classwise fixed-bin ECE, Brier and entropy."""
    confidence = p.max(1)
    label = p.argmax(1)

    def ece(score, truth):
        ids = np.minimum((score*bins).astype(int), bins-1)
        return float(sum(abs(score[ids == i].mean() - truth[ids == i].mean()) * np.mean(ids == i)
                         for i in np.unique(ids)))

    return {"ece": ece(confidence, label == y),
            "class_ece": [ece(p[:, i], y == i) for i in range(3)],
            "brier": float(np.mean(np.sum((p - np.eye(3)[y])**2, axis=1))),
            "nll": float(log_loss(y, p, labels=[0,1,2])),
            "entropy": float(np.mean(-np.sum(p*np.log(np.clip(p,1e-12,1)), axis=1)))}


def fit_calibrator(method, y, probability, minimum=45):
    if method == "temperature":
        return fit_temperature(y, probability)
    if method == "raw":
        return None
    predictors = []
    for label in range(3):
        target = y == label
        if method == "isotonic":
            if min(target.sum(), (~target).sum()) < minimum:
                raise ValueError("Isotonic positives or negatives below the prespecified minimum")
            model = IsotonicRegression(out_of_bounds="clip").fit(probability[:,label], target)
        else:
            logit = np.log(np.clip(probability[:,label], 1e-8, 1-1e-8)/np.clip(1-probability[:,label],1e-8,1))
            model = LogisticRegression().fit(logit[:,None], target)
        predictors.append(model)
    return predictors


def transform(method, fitted, probability):
    if method == "raw":
        return probability
    if method == "temperature":
        return temperature(probability, fitted)
    projected = []
    for label, model in enumerate(fitted):
        column = probability[:,label]
        if method == "isotonic":
            projected.append(model.predict(column))
        else:
            logit = np.log(np.clip(column,1e-8,1-1e-8)/np.clip(1-column,1e-8,1))
            projected.append(model.predict_proba(logit[:,None])[:,1])
    raw = np.clip(np.column_stack(projected), 1e-12, 1)
    return raw/raw.sum(1,keepdims=True)


def conformal_quantile(y, probability, alpha):
    """Finite sample split-conformal quantile for the score 1 minus class probability."""
    scores = np.sort(1-probability[np.arange(len(y)),y])
    rank = int(np.ceil((len(scores)+1)*(1-alpha)))
    return float(scores[rank-1]) if rank <= len(scores) else 1.


@dataclass
class Calibrated:
    base: object
    method: str
    fitted: object

    def probabilities(self, x):
        return transform(self.method, self.fitted, self.base.probabilities(x))


@dataclass
class NeuralUncertainty:
    models: list
    passes: int = 0

    def samples(self, x):
        if self.passes:
            return np.stack([self.models[0].probabilities(x, dropout=True, seed=42+i) for i in range(self.passes)])
        return np.stack([model.probabilities(x) for model in self.models])

    def probabilities(self, x):
        return self.samples(x).mean(axis=0)

