"""Paired stratified bootstrap on fixed retrospective predictions."""
import numpy as np


def paired_bootstrap(y, candidate, baseline, repetitions=1500, seed=717):
    """Return per-model and paired-difference percentile intervals."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == label) for label in range(3)]

    def scores(y, pred):
        cm = np.bincount(3*y + pred, minlength=9).reshape(3,3)
        totals = cm.sum(1)
        forecasts = cm.sum(0)
        tp = cm.diagonal()
        recall = tp / totals
        precision = np.divide(tp, forecasts, out=np.zeros(3), where=forecasts > 0)
        f1 = 2*tp/(totals+forecasts)
        return np.r_[f1.mean(), recall.mean(), precision, recall, f1]

    a = np.empty((repetitions, 11))
    b = np.empty_like(a)
    for i in range(repetitions):
        ids = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        a[i] = scores(y[ids], candidate[ids])
        b[i] = scores(y[ids], baseline[ids])
    names = ["macro_f1", "balanced_accuracy"] + [
        f"{label}_{metric}" for metric in ("precision", "recall", "f1") for label in ("slight", "serious", "fatal")]
    results = []
    direct_a, direct_b = scores(y, candidate), scores(y, baseline)
    for name, chain, estimate in (("selected", a, direct_a), ("baseline", b, direct_b),
                                  ("paired_difference", a-b, direct_a-direct_b)):
        low, high = np.quantile(chain, [.025,.975], axis=0)
        results.extend({"comparison": name, "metric": metric, "estimate": point,
                        "lower95": lo, "upper95": hi} for metric, point, lo, hi in zip(names, estimate, low, high))
    return results

