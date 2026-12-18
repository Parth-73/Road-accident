"""Baseline constructor for LogisticRegression."""


def build(parameters: dict, seed: int, weights: dict | None, threads: int):
    """Build a fresh classifier from the experiment configuration."""
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(random_state=seed, class_weight=weights, **parameters)

