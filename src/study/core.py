"""Shared development-only folds, experiment artifacts and selection rules."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import logging
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from src.common import CLASSES, ROOT, Run, atomic_bytes, read_json, write_json
from src.evaluate import PROBABILITY_COLUMNS, score
from src.feature_engineering import INCLUDED
from src.phase2.experiment import Phase2Run, macro_auprc, phase2_splits, predict
from src.preprocessing import make_preprocessor
from src.train import fit_model, make_model, parameters_for, training_signature

SEEDS = (42, 123, 717)
REFERENCE = "phase1_weighted_xgboost"


class StudyRun(Run):
    @property
    def base(self):
        return ROOT / "results" / ("remaining_smoke" if self.smoke else "")


@dataclass
class Partition:
    x: pd.DataFrame
    y: np.ndarray

    def take(self, indices):
        return Partition(self.x.iloc[indices], self.y[indices])


class Study:
    def __init__(self, smoke=False):
        self.run = StudyRun(smoke)
        raw, target, rows, digest = phase2_splits(Phase2Run(smoke))
        if set(rows["test"]) & (set(rows["train"]) | set(rows["validation"])):
            raise ValueError("Held-out indices overlap development rows")
        if set(rows["train"]) & set(rows["validation"]):
            raise ValueError("Training and validation overlap")
        self.rows = rows
        self.signature = digest
        self.pre = self.run.config("preprocessing")
        self.base = self.run.config("baselines")
        self.threads = self.base["threads"]
        self.train = Partition(raw.loc[rows["train"], INCLUDED], target.loc[rows["train"]].to_numpy())
        self.validation = Partition(raw.loc[rows["validation"], INCLUDED], target.loc[rows["validation"]].to_numpy())
        self.folds = 2 if smoke else 5

    def config(self, phase):
        return self.run.config(f"phase{phase}")

    def split(self, part, seed, folds=None):
        return StratifiedKFold(n_splits=folds or self.folds, shuffle=True, random_state=seed).split(part.x, part.y)

    def path(self, phase, relative):
        return self.run.path(f"phase{phase}/{relative}")

    def final_test(self):
        raw, target, rows, digest = phase2_splits(Phase2Run(self.run.smoke))
        if digest != self.signature or rows != self.rows:
            raise ValueError("Split changed since development")
        ids = rows["test"]
        return Partition(raw.loc[ids, INCLUDED], target.loc[ids].to_numpy())


@dataclass
class Tree:
    name: str
    processor: object
    model: object

    def probabilities(self, x):
        return predict(self.name, self.model, self.processor.transform(x))[1]


def fit_tree(study, part, name, seed, weights=None, budget=None, processor=None, extra=None):
    processor = processor or make_preprocessor(study.pre, native=name == "catboost")
    processor.fit(part.x, part.y)
    matrix = processor.transform(part.x)
    params = parameters_for(study.base, name, study.run.smoke)
    if budget is not None:
        params["iterations" if name == "catboost" else "n_estimators"] = budget
    params.update(extra or {})
    with threadpool_limits(limits=study.threads):
        model = make_model(name, params, seed, weights, study.threads)
        fit_model(name, model, matrix, part.y, weights, None)
    return Tree(name, processor, model)


def serialize(path, model):
    with BytesIO() as buffer:
        joblib.dump(model, buffer, compress=3)
        atomic_bytes(path, buffer.getvalue())


def metrics(y, probability, selected=None):
    result, per_class = score(y, probability.argmax(axis=1) if selected is None else selected, probability)
    return {**result, "macro_auprc": macro_auprc(y, probability),
            "serious_f1": per_class[1]["f1"], "fatal_support": per_class[2]["support"],
            "per_class": per_class}


def predictions(path, part, proba, decision=None):
    if len(proba) != len(part.y) or not np.allclose(proba.sum(axis=1), 1):
        raise ValueError("Invalid predictions")
    frame = pd.DataFrame(proba, index=part.x.index, columns=PROBABILITY_COLUMNS)
    frame["true"] = part.y
    frame["predicted"] = proba.argmax(axis=1) if decision is None else decision
    atomic_bytes(path, frame.to_csv(index_label="raw_row_index").encode())


def reorder(row):
    return (-row["macro_f1"], -row["balanced_accuracy"], -row["fatal_f1"], -row["fatal_recall"], row["key"])


def run_trials(study, phase, specifications, fit, seeds=(42,)):
    """Fit within each fold, score untouched validation, and checkpoint completed trials."""
    output = []
    for spec in specifications:
        for seed in seeds:
            key = f"{spec['id']}__s{seed}"
            target = study.path(phase, f"records/{key}.json")
            checkpoint = study.path(phase, f"checkpoints/{key}.joblib")
            dirty = study.path(phase, f"failures/{key}.json")
            signature = training_signature({"dataset_split": study.signature, "config": study.config(phase),
                                            "spec": spec, "seed": seed, "schema": 1})
            if target.exists():
                row = read_json(target)
                if row["signature"] != signature or not checkpoint.exists():
                    raise ValueError(f"Incompatible saved experiment {key}")
                output.append(row)
                continue
            logging.info("Phase %s %s", phase, key)
            try:
                oof = np.zeros((len(study.train.y), len(CLASSES)))
                folds = []
                start = perf_counter()
                for number, (tr, va) in enumerate(study.split(study.train, seed), 1):
                    model = fit(study.train.take(tr), spec, seed, number)
                    prob = model.probabilities(study.train.x.iloc[va])
                    oof[va] = prob
                    folds.append({"fold": number, **metrics(study.train.y[va], prob)})
                model = fit(study.train, spec, seed, 0)
                training_time = perf_counter() - start
                start = perf_counter()
                prob = model.probabilities(study.validation.x)
                duration = perf_counter() - start
                serialize(checkpoint, model)
                if hasattr(model, "history"):
                    write_json(study.path(phase, f"curves/{key}.json"), model.history)
                predictions(study.path(phase, f"oof/{key}.csv"), study.train, oof)
                predictions(study.path(phase, f"validation/{key}.csv"), study.validation, prob)
                row = dict(signature=signature, phase=phase, key=key, seed=seed, **spec,
                           train_size=len(study.train.y), cv_mean=float(np.mean([r["macro_f1"] for r in folds])),
                           cv_std=float(np.std([r["macro_f1"] for r in folds], ddof=1)), folds=folds,
                           training_seconds=training_time, inference_seconds=duration,
                           model_bytes=checkpoint.stat().st_size, parameters_count=getattr(model, "parameter_count", None),
                           peak_gpu_bytes=getattr(model, "peak_gpu_bytes", None),
                           device=getattr(model, "device", "cpu"), **metrics(study.validation.y, prob))
                write_json(target, row)
                dirty.unlink(missing_ok=True)
                output.append(row)
            except Exception as error:
                logging.exception("Failed %s", key)
                write_json(dirty, {"key": key, "error": repr(error), "spec": spec, "seed": seed})
    return output


def phase_report(study, phase, rows, narrative, extras=None):
    """Summarize measured validation results and link the full experiment tables."""
    if not rows:
        raise RuntimeError(f"Phase {phase} produced no complete experiments")
    ordered = sorted(rows, key=reorder)
    winner = min((row for row in rows if row["seed"] == 42), key=reorder)
    path = study.path(phase, "metrics.csv")
    view = pd.DataFrame(ordered)
    view.drop(columns=["per_class", "folds"], errors="ignore").to_csv(path, index=False)
    pd.DataFrame([{"key": row["key"], "seed": row["seed"], **item}
                  for row in rows for item in row["per_class"]]).to_csv(study.path(phase, "per_class.csv"), index=False)
    write_json(study.path(phase, "summary.json"), {"winner": winner["key"], "rows": ordered, "extras": extras or {}})
    failures = list(study.path(phase, "failures/index.json").parent.glob("*.json"))
    columns = ["key", "macro_f1", "cv_mean", "cv_std", "balanced_accuracy", "fatal_precision", "fatal_recall", "fatal_support"]
    report = f"# Phase {phase}\n\n{narrative}\n\nMeasured validation results ({len(rows)} completed, {len(failures)} recorded failures). "
    report += f"Full Phase 1 benchmark validation macro F1: 0.4723.\n\n{view[columns].to_markdown(index=False, floatfmt='.4f')}\n"
    atomic_bytes(study.path(phase, "report.md"), report.encode())
    return winner

