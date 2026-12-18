"""Nested OOF training of ensemble weights, calibration and stacking."""
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight

from src.advanced_models import fit_neural
from src.ensembles import Ensemble, fit_temperature
from src.losses import effective_weights
from src.phase2.augmentation import augment
from src.study.core import Partition, fit_tree, phase_report, run_trials
from src.study.phase6 import best_architecture


def run(study):
    cfg = study.config(7)
    best = best_architecture(study)
    architectures = [*cfg["base_trees"], best["model"]]
    kinds = ["hard", "soft", "weighted", "calibrated", "stack_logistic", "stack_gradient"]
    specs = [{"id": name, "model": "ensemble", "ensemble": name, "neural_base": best["key"]} for name in kinds]
    cache = {}

    def balanced(y):
        return compute_class_weight("balanced", classes=np.arange(3), y=y)

    def train(part, name, seed):
        if name in cfg["base_trees"]:
            return fit_tree(study, part, name, seed, dict(enumerate(balanced(part.y))),
                            8 if study.run.smoke else None if name == "xgboost" else cfg["trees"])
        setting = dict(study.config(6), epochs=cfg["neural_epochs"])
        loss = best["loss"]
        gamma = 2. if "focal" in loss else 0.
        weight_fn = balanced if loss == "balanced" else (
            lambda y: effective_weights(y, setting["beta"])) if loss == "effective_focal" else None
        transform = None
        if loss == "strong_oversampling":
            def transform(real):
                settings = study.run.config("augmentation")
                added = augment(real.x, real.y, "random_oversampling", settings["ratios"]["strong"], study.pre, seed)
                return Partition(added.frame, added.target)
        return fit_neural(study, part, name, seed, setting, gamma, weight_fn, transform)

    def fit(part, spec, seed, fold):
        if (seed, fold) not in cache:
            start = perf_counter()
            p = np.zeros((len(part.y), len(architectures), 3))
            inner_folds = 2 if study.run.smoke else cfg["meta_folds"]
            for train_index, hold_index in study.split(part, seed, inner_folds):
                for index, name in enumerate(architectures):
                    model = train(part.take(train_index), name, seed)
                    p[hold_index, index] = model.probabilities(part.x.iloc[hold_index])
            if not np.allclose(p.sum(axis=2), 1., atol=1e-5):
                raise ValueError("Inner OOF predictions incomplete")
            models = [train(part, name, seed) for name in architectures]
            cache[seed, fold] = p, models, perf_counter() - start
        p, models, _ = cache[seed, fold]
        method = spec["ensemble"]
        w = np.ones(len(models)) / len(models)
        if method == "weighted":
            options = np.vstack([w, np.random.default_rng(seed).dirichlet(w*len(w), cfg["weight_samples"])])
            w = max(options, key=lambda a: f1_score(part.y, np.average(p, axis=1, weights=a).argmax(1),
                                                    labels=[0, 1, 2], average="macro", zero_division=0))
        temperatures = [fit_temperature(part.y, p[:, k]) for k in range(len(models))] if method == "calibrated" else []
        layers = {"stack_logistic": LogisticRegression(max_iter=500, class_weight="balanced"),
                  "stack_gradient": HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=12, random_state=seed,
                                                                  class_weight="balanced")}
        meta = layers.get(method)
        if meta is not None:
            meta.fit(p.reshape(len(p), -1), part.y)
        return Ensemble(models, method, w, temperatures, meta)

    rows = run_trials(study, 7, specs, fit)
    # Report shared base training separately because later policies reuse it.
    costs = {str(fold): elapsed for (_, fold), (_, _, elapsed) in cache.items()}
    return phase_report(study, 7, rows, "Each outer fold builds fresh inner OOF scores for meta-model fitting, "
                        "weight optimization and temperature calibration. Base models then refit on the outer "
                        "training records. Hard voting uses class vote fractions. Base training is shared across "
                        "policies; later policy times are incremental. Selected neural architecture: "
                        f"{best['model']}.", {"shared_base_training_seconds_by_fold": costs})

