"""Baseline constructor for SVC."""


def build(parameters: dict, seed: int, weights: dict | None, threads: int):
    """Build a fresh classifier from the experiment configuration."""
    from sklearn.svm import SVC

    return SVC(random_state=seed, class_weight=weights, **parameters)

