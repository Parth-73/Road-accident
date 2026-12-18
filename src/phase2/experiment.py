"""Run validation screening, locked finalist CV and final test evaluation."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import logging
import os
from pathlib import Path
import random
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from src.common import CLASSES, LABELS, ROOT, Run, atomic_bytes, read_json, write_json
from src.evaluate import PROBABILITY_COLUMNS, align_probabilities, score
from src.preprocessing import load_splits, make_preprocessor, split_rows
from src.train import class_weights, fit_model, make_model, model_input, parameters_for, training_signature
from src.phase2.augmentation import augment


@dataclass(frozen=True)
class Phase2Run(Run):
    """Resolve outputs independently of the Phase 1 directories."""
    @property
    def base(self) -> Path:
        return ROOT / "phase2" / ("smoke" if self.smoke else "full")


@dataclass
class Experiment:
    """Configuration and frozen inputs for a Phase 2 invocation."""
    run: Phase2Run
    pre: dict
    baselines: dict
    config: dict
    signature: str
    x_train: pd.DataFrame
    y_train: np.ndarray
    x_val: pd.DataFrame
    y_val: np.ndarray

    @classmethod
    def load(cls, run: Phase2Run) -> "Experiment":
        """Load the existing Phase 1 assignments without writing to them."""
        x, y, rows, split_hash = phase2_splits(run)
        pre = run.config("preprocessing")
        baseline = run.config("baselines")
        config = run.config("augmentation")
        signature = training_signature({"split": split_hash, "baseline": baseline, "augmentation": config,
                                        "format": 1})
        return cls(run, pre, baseline, config, signature,
                   x.loc[rows["train"]], y.loc[rows["train"]].to_numpy(),
                   x.loc[rows["validation"]], y.loc[rows["validation"]].to_numpy())

    @property
    def ratios(self) -> list[str]:
        return self.config["smoke_ratios"] if self.run.smoke else list(self.config["ratios"])

    @property
    def folds(self) -> int:
        return 2 if self.run.smoke else self.baselines["cv_folds"]

    def augment(self, x: pd.DataFrame, y: np.ndarray, strategy: str, ratio_name: str, offset: int = 0):
        """Resample the supplied training partition with the documented ratio."""
        return augment(x, y, strategy, self.config["ratios"][ratio_name], self.pre,
                       self.pre["seed"] + offset, self.config["smote_neighbors"])

    def key(self, model: str, strategy: str, ratio: str) -> str:
        """Return a stable identifier for a fitted configuration."""
        return f"{model}__{strategy}__{ratio}"

    def metadata(self, model: str, strategy: str, ratio: str) -> dict:
        """Identify the model and requested minority targets."""
        return {"key": self.key(model, strategy, ratio), "model": model, "strategy": strategy, "ratio": ratio,
                **{f"target_{label}": share for label, share in self.config["ratios"][ratio].items()}}

    def checked_json(self, where: str) -> dict | None:
        """Load resumable metadata and detect changed inputs."""
        path = self.run.path(where)
        if not path.exists():
            return None
        payload = read_json(path)
        if payload["signature"] != self.signature:
            raise ValueError(f"Previous Phase 2 artifacts at {path} have a different experiment signature")
        return payload

    def save_json(self, where: str, payload: dict) -> None:
        """Persist a signed Phase 2 artifact."""
        write_json(self.run.path(where), {"signature": self.signature, **payload})


def phase2_splits(run: Phase2Run) -> tuple[pd.DataFrame, pd.Series, dict, str]:
    """Use the full saved split, or derive a smoke split solely from its training rows."""
    x, y, partitions, signature = load_splits(Run())
    if not run.smoke:
        return x, y, partitions, signature
    config = run.config("preprocessing")
    source = y.loc[partitions["train"]]
    if len(source) > config["smoke_rows"]:
        source, _ = train_test_split(source, train_size=config["smoke_rows"],
                                     random_state=config["seed"], stratify=source)
    rows = split_rows(source.sort_index(), config)
    signature = training_signature({"parent": signature, "smoke_training_only_rows": rows})
    return x, y, rows, signature


def predict(model_name: str, model, values) -> tuple[np.ndarray, np.ndarray]:
    """Align probabilities to the Phase 1 class IDs for all classifiers."""
    values = model_input(model_name, values)
    p = align_probabilities(model.predict_proba(values), model.classes_)
    predicted = p.argmax(axis=1) if model_name == "mlp" else np.asarray(model.predict(values)).ravel().astype(int)
    return predicted, p


def macro_auprc(target: np.ndarray, probabilities: np.ndarray) -> float:
    """Average trapezoidal one-vs-rest precision-recall areas."""
    areas = []
    for label in LABELS:
        precision, recall, _ = precision_recall_curve(target == label, probabilities[:, label])
        areas.append(auc(recall, precision))
    return float(np.mean(areas))


def fit(phase: Experiment, model_name: str, strategy: str, x_real: pd.DataFrame, data,
        validation: tuple | None) -> tuple:
    """Fit unchanged Phase 1 transforms on real training, then fit on its augmented rows."""
    spec = phase.baselines["models"][model_name]
    parameters = parameters_for(phase.baselines, model_name, phase.run.smoke)
    processor = make_preprocessor(phase.pre, spec.get("scaled", False), model_name == "catboost")
    processor.fit(x_real)
    train_x = processor.transform(data.frame)
    seed = phase.pre["seed"]
    random.seed(seed)
    np.random.seed(seed)
    weights = class_weights(data.target, "class_weighted") if strategy == "smotenc_weighted" else None
    model = make_model(model_name, parameters, seed, weights, phase.baselines["threads"])
    fit_val = (processor.transform(validation[0]), validation[1]) if model_name == "mlp" else None
    fit_model(model_name, model, train_x, data.target, weights, fit_val)
    return processor, model, parameters, weights


def validation_fit(phase: Experiment, model_name: str, strategy: str, ratio: str, data=None) -> dict:
    """Train, predict untouched validation rows and persist the fit for reuse."""
    metadata = phase.metadata(model_name, strategy, ratio)
    key = metadata["key"]
    location = f"metrics/validation_runs/{key}.json"
    checkpoint = phase.run.path(f"checkpoints/{key}.joblib")
    old = phase.checked_json(location)
    if old is not None and checkpoint.exists():
        row = old["row"]
        if "macro_auprc" not in row:
            bundle = joblib.load(checkpoint)
            _, probability = predict(model_name, bundle["model"], bundle["preprocessor"].transform(phase.x_val))
            row["macro_auprc"] = macro_auprc(phase.y_val, probability)
            phase.save_json(location, {"row": row})
        return row
    logging.info("Validation fit %s", key)
    start = perf_counter()
    if data is None:
        data = phase.augment(phase.x_train, phase.y_train, strategy, ratio)
    processor, model, params, weights = fit(phase, model_name, strategy, phase.x_train, data,
                                           (phase.x_val, phase.y_val))
    elapsed = perf_counter() - start
    predicted, probability = predict(model_name, model, processor.transform(phase.x_val))
    metrics, classes = score(phase.y_val, predicted, probability)
    metrics["macro_auprc"] = macro_auprc(phase.y_val, probability)
    row = {**metadata, **metrics, "per_class": classes, "training_seconds": elapsed,
           "train_counts": np.bincount(data.target, minlength=3).tolist(),
           "parameters": params, "weights": weights, "device": getattr(model, "training_device", "cpu")}
    buffer = BytesIO()
    joblib.dump({"preprocessor": processor, "model": model, "signature": phase.signature}, buffer, compress=3)
    atomic_bytes(checkpoint, buffer.getvalue())
    phase.save_json(location, {"row": row})
    return row


def screening_rows(phase: Experiment) -> list[dict]:
    """Require the entire predeclared screen before choosing finalists."""
    rows = []
    for model in phase.config["screen_models"]:
        for strategy in phase.config["strategies"]:
            for ratio in phase.ratios:
                key = phase.key(model, strategy, ratio)
                result = phase.checked_json(f"metrics/validation_runs/{key}.json")
                if result is None or not phase.run.path(f"checkpoints/{key}.joblib").exists():
                    raise ValueError(f"Screen incomplete: missing {key}")
                rows.append(validation_fit(phase, model, strategy, ratio))
    return rows


def screen(phase: Experiment, selected: str | None = None, chosen_ratio: str | None = None) -> None:
    """Evaluate every scheduled ratio and strategy on untouched validation records."""
    models = phase.config["screen_models"]
    if selected and selected not in models:
        raise ValueError(f"Screen models: {models}")
    if chosen_ratio is not None and chosen_ratio not in phase.ratios:
        raise ValueError(f"Available ratios: {phase.ratios}")
    for ratio in ([chosen_ratio] if chosen_ratio else phase.ratios):
        last_data = None
        for strategy in phase.config["strategies"]:
            for name in ([selected] if selected else models):
                key = phase.key(name, strategy, ratio)
                if (phase.checked_json(f"metrics/validation_runs/{key}.json") is not None
                        and phase.run.path(f"checkpoints/{key}.joblib").exists()):
                    continue
                kind = "smotenc" if strategy.startswith("smotenc") else strategy
                if last_data is None or last_data.kind != kind:
                    last_data = phase.augment(phase.x_train, phase.y_train, kind, ratio)
                validation_fit(phase, name, strategy, ratio, last_data)
    if selected is None and chosen_ratio is None:
        phase.save_json("metrics/screening.json", {"rows": screening_rows(phase)})


def rank(row: dict) -> tuple:
    """Rank exclusively by validation macro F1, then stable identifiers for ties."""
    return -row["macro_f1"], row["key"]


def choose_configs(phase: Experiment, rows: list[dict]) -> list[tuple[str, str]]:
    """Choose two distinct augmentation configurations using screened models."""
    pairs = list(dict.fromkeys((row["strategy"], row["ratio"]) for row in sorted(rows, key=rank)))
    limit = phase.config["smoke_finalist_count" if phase.run.smoke else "finalist_count"]
    return pairs[:limit]


def cross_validate(phase: Experiment, name: str, strategy: str, ratio: str) -> list[dict]:
    """Train and augment afresh inside each fold, saving fold results for resumption."""
    key = phase.key(name, strategy, ratio)
    seed = phase.pre["seed"]
    splitter = StratifiedKFold(n_splits=phase.folds, shuffle=True, random_state=seed)
    results = []
    for fold, (train, val) in enumerate(splitter.split(phase.x_train, phase.y_train), 1):
        path = f"metrics/cv_folds/{key}__{fold}.json"
        old = phase.checked_json(path)
        if old and "macro_auprc" in old["row"]:
            results.append(old["row"])
            continue
        logging.info("CV %s fold %s/%s", key, fold, phase.folds)
        stop = None
        if name == "mlp":
            train, inner_val = train_test_split(train, test_size=.15, stratify=phase.y_train[train],
                                                 random_state=seed + fold)
            stop = (phase.x_train.iloc[inner_val], phase.y_train[inner_val])
        real = phase.x_train.iloc[train]
        data = phase.augment(real, phase.y_train[train], strategy, ratio, fold)
        processor, model, _, _ = fit(phase, name, strategy, real, data, stop)
        predicted, probability = predict(name, model, processor.transform(phase.x_train.iloc[val]))
        metrics, classes = score(phase.y_train[val], predicted, probability)
        metrics["macro_auprc"] = macro_auprc(phase.y_train[val], probability)
        row = {**phase.metadata(name, strategy, ratio), "fold": fold, **metrics, "per_class": classes,
               "real_fit_rows": len(train), "fold_validation_rows": len(val),
               "early_stop_rows": len(stop[0]) if stop is not None else 0,
               "train_counts": np.bincount(data.target, minlength=3).tolist()}
        phase.save_json(path, {"row": row})
        results.append(row)
    return results


def cv_worker(run: Phase2Run, name: str, strategy: str, ratio: str) -> list[dict]:
    """Run an independent CV workload in a Windows-compatible worker."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    phase = Experiment.load(run)
    with threadpool_limits(limits=phase.baselines["threads"]):
        return cross_validate(phase, name, strategy, ratio)


def finalists(phase: Experiment, jobs: int) -> None:
    """Expand selected configurations and freeze model rank before test access."""
    screened = screening_rows(phase)
    phase.save_json("metrics/screening.json", {"rows": screened})
    configs = choose_configs(phase, screened)
    validated = []
    for strategy, ratio in configs:
        for name in phase.config["final_models"]:
            validated.append(validation_fit(phase, name, strategy, ratio))
    validated.sort(key=rank)
    frozen = {"configs": [list(config) for config in configs], "winner": validated[0]["key"],
              "validation": validated}
    phase.save_json("metrics/frozen_selection.json", frozen)
    tasks = [(row["model"], row["strategy"], row["ratio"]) for row in validated]
    completed = []
    if jobs == 1:
        for task in tasks:
            completed.extend(cross_validate(phase, *task))
    else:
        # Submit the most time-consuming configurations first to keep workers occupied.
        longest_first = sorted(tasks, key=lambda task: task[0] not in {"catboost", "mlp"})
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {task: pool.submit(cv_worker, phase.run, *task) for task in longest_first}
            for task in tasks:
                completed.extend(futures[task].result())
    phase.save_json("metrics/cross_validation.json", {"rows": completed})


def test_finalists(phase: Experiment) -> None:
    """Score only preselected checkpoints on Phase 1's frozen test records."""
    selection = phase.checked_json("metrics/frozen_selection.json")
    cv = phase.checked_json("metrics/cross_validation.json")
    if not selection or not cv:
        raise ValueError("Complete validation selection and cross-validation before final test scoring")
    expected_folds = {(row["key"], fold) for row in selection["validation"]
                      for fold in range(1, phase.folds + 1)}
    received_folds = {(row["key"], row["fold"]) for row in cv["rows"]}
    if received_folds != expected_folds or len(cv["rows"]) != len(expected_folds):
        raise ValueError("Cross-validation records do not match frozen selection")
    x, y, split, _ = phase2_splits(phase.run)
    test_x, test_y = x.loc[split["test"]], y.loc[split["test"]].to_numpy()
    results = []
    for row in selection["validation"]:
        key = row["key"]
        bundle = joblib.load(phase.run.path(f"checkpoints/{key}.joblib"))
        if bundle["signature"] != phase.signature:
            raise ValueError(f"Checkpoint signature mismatch: {key}")
        predicted, probabilities = predict(row["model"], bundle["model"],
                                            bundle["preprocessor"].transform(test_x))
        metrics, classes = score(test_y, predicted, probabilities)
        metrics["macro_auprc"] = macro_auprc(test_y, probabilities)
        results.append({**phase.metadata(row["model"], row["strategy"], row["ratio"]),
                        **metrics, "per_class": classes})
        output = pd.DataFrame(probabilities, index=test_x.index, columns=PROBABILITY_COLUMNS)
        output.insert(0, "predicted_severity", [CLASSES[label] for label in predicted])
        output.insert(0, "true_severity", [CLASSES[label] for label in test_y])
        output.to_csv(phase.run.path(f"predictions/{key}.csv"), index_label="raw_row_index")
    phase.save_json("metrics/test.json", {"rows": results})


def execute(stage: str, run: Phase2Run, model: str | None = None,
            ratio: str | None = None, jobs: int = 1) -> None:
    """Execute the requested Phase 2 stage without touching Phase 1 outputs."""
    phase = Experiment.load(run)
    if run.smoke:
        _, _, rows, parent_signature = phase2_splits(run)
        phase.save_json("metrics/smoke_splits.json", {"parent_training_sample_signature": parent_signature, "rows": rows})
    phase.save_json("metrics/configuration.json", {"augmentation": phase.config, "preprocessing": phase.pre,
                    "baseline": phase.baselines, "folds": phase.folds, "smoke": run.smoke})
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with threadpool_limits(limits=phase.baselines["threads"]):
        if stage in {"phase2", "phase2-screen"}:
            screen(phase, model, ratio)
        if stage in {"phase2", "phase2-final"}:
            finalists(phase, jobs)
            test_finalists(phase)
        if stage in {"phase2", "phase2-quality"}:
            from src.phase2.quality import diagnostics

            diagnostics(phase)
        if stage in {"phase2", "phase2-report"}:
            from src.phase2.reporting import report

            report(phase)

