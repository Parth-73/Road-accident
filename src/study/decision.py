"""Multiclass cost and threshold policies with a prespecified fatal precision floor."""
from dataclasses import dataclass
from itertools import product

import numpy as np

COST = np.array([[0, 1, 2], [3, 0, 2], [10, 5, 0]], dtype=float)


def decide(probabilities, thresholds=None, cost=None):
    """Resolve simultaneous thresholds by largest relative exceedance, falling back to argmax."""
    if cost is not None:
        return (probabilities @ cost).argmin(axis=1)
    if thresholds is None:
        return probabilities.argmax(axis=1)
    relative = probabilities / np.asarray(thresholds)
    passes = relative >= 1
    # A fallback is only eligible for non-fatal classes when fatal has not passed its threshold.
    fallback = probabilities[:, :2].argmax(axis=1)
    return np.where(passes.any(axis=1), np.where(passes, relative, -1).argmax(axis=1), fallback)


def select_thresholds(y, probability, grid, precision_floor):
    """Maximize macro F1 given a nonzero, precision-constrained fatal decision set."""
    best = None
    for values in product(grid, repeat=3):
        pred = decide(probability, values)
        cm = np.bincount(3*y + pred, minlength=9).reshape(3, 3)
        predicted = cm.sum(axis=0)
        actual = cm.sum(axis=1)
        if predicted[2] == 0 or cm[2, 2] / predicted[2] < precision_floor:
            continue
        f1 = np.divide(2 * cm.diagonal(), actual + predicted).mean()
        rank = (float(f1), float(cm[2, 2] / actual[2]), tuple(values))
        if best is None or rank > best:
            best = rank
    return None if best is None else list(best[2])


@dataclass
class DecisionModel:
    base: object
    thresholds: list | None = None
    use_cost: bool = False

    def probabilities(self, x):
        return self.base.probabilities(x)

    def decision(self, probabilities):
        return decide(probabilities, self.thresholds, COST if self.use_cost else None)

