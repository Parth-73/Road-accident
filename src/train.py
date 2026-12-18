"""Run reproducible standard and weighted baselines and training-only CV."""
from hashlib import sha256
from importlib import import_module
from io import BytesIO
import json
import logging
import os
import random
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from threadpoolctl import threadpool_limits

from src.common import LABELS, Run, atomic_bytes
from src.preprocessing import load_splits, make_preprocessor

EXPERIMENTS = ("standard", "class_weighted")
MODULES = {"xgboost": "xgboost_model", "lightgbm": "lightgbm_model", "catboost": "catboost_model"}


def training_signature(config: dict) -> str:
    """Fingerprint the baseline configuration to detect stale artifacts."""
    return sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def parameters_for(config: dict, model: str, smoke: bool) -> dict:
    """Get the declared classifier parameters for the run mode."""
    parameters = config["models"][model]["parameters"].copy()
    if smoke:
        parameters.update(config["smoke_overrides"].get(model, {}))
    return parameters


def model_path(run: Run, name: str, experiment: str):
    """Locate a fitted estimator bundle."""
    return run.path(f"models/{name}__{experiment}.joblib")


def class_weights(y: np.ndarray, experiment: str) -> dict | None:
    """Estimate balanced weights on the current training partition."""
    if experiment == "standard":
        return None
    weights = compute_class_weight("balanced", classes=np.asarray(LABELS), y=y)
    return dict(zip(LABELS, map(float, weights)))


def make_model(name: str, params: dict, seed: int, weights: dict | None, threads: int):
    """Construct one baseline without importing unrelated ML frameworks."""
    if name == "dummy":
        return DummyClassifier(**params)
    if name == "mlp":
        from src.models.mlp import MLP

        return MLP(params, seed, weights, threads)
    module = import_module(f"src.models.{MODULES.get(name, name)}")
    return module.build(params, seed, weights, threads)


def model_input(name: str, values):
    """Give LightGBM stable feature names for both fit and prediction."""
    if name == "lightgbm":
        return pd.DataFrame(values, columns=[f"feature_{index}" for index in range(values.shape[1])])
    return values


def fit_model(name: str, model, x, y: np.ndarray, weights: dict | None, validation: tuple | None) -> None:
    """Route native categories, sample weights and MLP validation inputs."""
    x = model_input(name, x)
    if name == "mlp":
        model.fit(x, y, *validation)
    elif name == "catboost":
        model.fit(x, y, cat_features=list(x.select_dtypes(include="object").columns))
    elif name == "xgboost" and weights is not None:
        model.fit(x, y, sample_weight=np.asarray([weights[label] for label in y]))
    else:
        model.fit(x, y)


def cross_validate(name: str, params: dict, experiment: str, x, y: np.ndarray,
                   preprocessing: dict, model_config: dict, threads: int, folds: int) -> dict:
    """Fit a fresh preprocessor and compute fresh weights inside each training fold."""
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=preprocessing["seed"])
    metrics = []
    cv_params = {**params, "probability": False} if name == "svm" else params
    for fold, (train, val) in enumerate(splitter.split(x, y), start=1):
        preprocessor = make_preprocessor(preprocessing, model_config.get("scaled", False), name == "catboost")
        train_x = preprocessor.fit_transform(x.iloc[train])
        val_x = preprocessor.transform(x.iloc[val])
        weights = class_weights(y[train], experiment)
        model = make_model(name, cv_params, preprocessing["seed"], weights, threads)
        fit_model(name, model, train_x, y[train], weights, None)
        preds = model.predict(model_input(name, val_x)).ravel()
        metrics.append({"fold": fold, "macro_f1": f1_score(y[val], preds, labels=LABELS,
                                                           average="macro", zero_division=0),
                        "balanced_accuracy": balanced_accuracy_score(y[val], preds)})
    summary = {"status": "completed", "folds": folds, "fold_scores": metrics}
    for metric in ("macro_f1", "balanced_accuracy"):
        values = [result[metric] for result in metrics]
        summary[f"mean_{metric}"] = float(np.mean(values))
        summary[f"std_{metric}"] = float(np.std(values, ddof=1))
    return summary


def train(run: Run, selected: str | None = None) -> None:
    """Fit requested baselines and persist models using training and validation rows."""
    x, y, rows, signature = load_splits(run)
    config = run.config("baselines")
    preprocessing = run.config("preprocessing")
    threads = config["threads"]
    seed = preprocessing["seed"]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    x_train, y_train = x.loc[rows["train"]], y.loc[rows["train"]].to_numpy()
    x_val, y_val = x.loc[rows["validation"]], y.loc[rows["validation"]].to_numpy()
    if selected is not None and selected not in config["models"]:
        raise ValueError(f"Unknown model {selected}; available: {', '.join(config['models'])}")
    with threadpool_limits(limits=threads):
        for name, spec in config["models"].items():
            if selected is not None and name != selected:
                continue
            params = parameters_for(config, name, run.smoke)
            for experiment in EXPERIMENTS:
                if experiment == "class_weighted" and name == "dummy":
                    continue
                logging.info("Fitting %s %s (%s)", spec["id"], name, experiment)
                weights = class_weights(y_train, experiment)
                start = perf_counter()
                preprocessor = make_preprocessor(preprocessing, spec.get("scaled", False), name == "catboost")
                train_x = preprocessor.fit_transform(x_train)
                model = make_model(name, params, seed, weights, threads)
                val = (preprocessor.transform(x_val), y_val) if name == "mlp" else None
                fit_model(name, model, train_x, y_train, weights, val)
                seconds = perf_counter() - start
                if name == "mlp":
                    cv = {"status": "omitted: MLP uses the fixed validation partition for early stopping"}
                else:
                    folds = 2 if run.smoke else config["cv_folds"]
                    cv = cross_validate(name, params, experiment, x_train, y_train, preprocessing, spec, threads, folds)
                bundle = {"model": model, "preprocessor": preprocessor, "training_seconds": seconds,
                          "weights": weights, "parameters": params, "cv": cv, "split_signature": signature,
                          "training_signature": training_signature(config)}
                with BytesIO() as stream:
                    joblib.dump(bundle, stream, compress=3)
                    atomic_bytes(model_path(run, name, experiment), stream.getvalue())

