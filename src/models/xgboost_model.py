"""Baseline constructor for XGBClassifier."""


def build(parameters: dict, seed: int, weights: dict | None, threads: int):
    """Build a fresh classifier from the experiment configuration."""
    from xgboost import XGBClassifier

    return XGBClassifier(random_state=seed, n_jobs=threads, tree_method='hist', **parameters)

