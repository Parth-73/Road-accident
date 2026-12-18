"""Baseline constructor for RandomForestClassifier."""


def build(parameters: dict, seed: int, weights: dict | None, threads: int):
    """Build a fresh classifier from the experiment configuration."""
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(random_state=seed, class_weight=weights, n_jobs=threads, **parameters)

