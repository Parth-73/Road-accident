"""Baseline constructor for LGBMClassifier."""


def build(parameters: dict, seed: int, weights: dict | None, threads: int):
    """Build a fresh classifier from the experiment configuration."""
    from lightgbm import LGBMClassifier

    return LGBMClassifier(random_state=seed, n_jobs=threads, class_weight=weights, verbosity=-1, deterministic=True, force_col_wise=True, **parameters)

