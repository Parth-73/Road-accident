"""Baseline constructor for DecisionTreeClassifier."""


def build(parameters: dict, seed: int, weights: dict | None, threads: int):
    """Build a fresh classifier from the experiment configuration."""
    from sklearn.tree import DecisionTreeClassifier

    return DecisionTreeClassifier(random_state=seed, class_weight=weights, **parameters)

