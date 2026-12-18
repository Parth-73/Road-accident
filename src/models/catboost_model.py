"""Baseline constructor for CatBoostClassifier."""


def build(parameters: dict, seed: int, weights: dict | None, threads: int):
    """Build a fresh classifier from the experiment configuration."""
    from catboost import CatBoostClassifier

    return CatBoostClassifier(random_seed=seed, class_weights=weights, thread_count=threads, verbose=False, allow_writing_files=False, **parameters)

