"""Tune the Phase 2 recommendation using only the frozen training partition."""
from dataclasses import dataclass
from io import BytesIO
import logging
from pathlib import Path
from time import perf_counter

from filelock import FileLock
import joblib
import numpy as np
import optuna
from optuna.trial import TrialState
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from src.common import CLASSES, LABELS, ROOT, Run, atomic_bytes, read_json, write_json
from src.evaluate import PROBABILITY_COLUMNS, score
from src.phase2.augmentation import augment
from src.phase2.experiment import Phase2Run, macro_auprc, phase2_splits, predict
from src.preprocessing import make_preprocessor
from src.train import fit_model, make_model, parameters_for, training_signature


@dataclass(frozen=True)
class Phase3Run(Run):
    """Store Phase 3 outputs separately from all previous phases."""
    @property
    def base(self) -> Path:
        return ROOT / "phase3" / ("smoke" if self.smoke else "full")


@dataclass
class Settings:
    """Frozen protocol and selected Phase 2 starting point."""
    run: Phase3Run
    config: dict
    pre: dict
    ratio: dict
    base_parameters: dict
    signature: str
    seed: int
    threads: int
    folds: int

    @classmethod
    def load(cls, run: Phase3Run, split_signature: str) -> "Settings":
        """Bind the study to the prior selection, split and search space."""
        config = run.config("optimization")
        pre = run.config("preprocessing")
        baselines = run.config("baselines")
        prior = read_json(Phase2Run().path("metrics/frozen_selection.json"))
        key = "__".join(config[name] for name in ("model", "strategy", "ratio"))
        if prior["winner"] != key:
            raise ValueError(f"The search configuration must match the frozen Phase 2 winner: {prior['winner']}")
        parameters = parameters_for(baselines, config["model"], run.smoke)
        ratio = run.config("augmentation")["ratios"][config["ratio"]]
        folds = config["smoke_folds"] if run.smoke else baselines["cv_folds"]
        signature = training_signature({"split": split_signature, "phase2": prior["signature"], "ratio": ratio,
                                        "preprocessing": pre, "parameters": parameters, "config": config,
                                        "threads": baselines["threads"], "folds": folds,
                                        "optuna": optuna.__version__, "schema": 1})
        return cls(run, config, pre, ratio, parameters, signature, pre["seed"], baselines["threads"], folds)

    @property
    def budget(self) -> int:
        return self.config["smoke_trials" if self.run.smoke else "trials"]

    def load_json(self, path: str) -> dict:
        """Read a checkpoint and verify that it belongs to this protocol."""
        payload = read_json(self.run.path(path))
        if payload.get("signature") != self.signature:
            raise ValueError(f"Protocol changed since {path} was generated. Archive the earlier run first.")
        return payload

    def save_json(self, path: str, **values) -> None:
        """Save a signed record for downstream stages."""
        write_json(self.run.path(path), {"signature": self.signature, **values})


@dataclass(frozen=True)
class Fold:
    """Trial-independent data transformed using one real training fold."""
    index: int
    train_x: np.ndarray
    train_y: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray
    train_rows: list[int]
    validation_rows: list[int]


def resample(settings: Settings, x: pd.DataFrame, y: np.ndarray, offset: int):
    """Apply the Phase 2 strategy with the corresponding fold seed."""
    return augment(x, y, settings.config["strategy"], settings.ratio, settings.pre, settings.seed + offset)


def prepare_folds(settings: Settings, x: pd.DataFrame, y: np.ndarray) -> list[Fold]:
    """Fit transforms and resample independently inside each training fold."""
    splitter = StratifiedKFold(n_splits=settings.folds, shuffle=True, random_state=settings.seed)
    folds = []
    for number, (train, val) in enumerate(splitter.split(x, y), 1):
        real = x.iloc[train]
        processor = make_preprocessor(settings.pre).fit(real)
        augmented = resample(settings, real, y[train], number)
        folds.append(Fold(number, processor.transform(augmented.frame), augmented.target,
                          processor.transform(x.iloc[val]), y[val],
                          list(map(int, real.index)), list(map(int, x.iloc[val].index))))
    return folds


def anchor(settings: Settings) -> dict:
    """Materialize the default Phase 2 parameter vector as the first trial."""
    defaults = {"min_child_samples": 20, "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 0.0}
    return {key: settings.base_parameters.get(key, defaults.get(key)) for key in settings.config["search"]}


def trial_parameters(settings: Settings, trial: optuna.Trial) -> dict:
    """Sample model parameters and activate row bagging when subsampling."""
    choices = {}
    for name, configured in settings.config["search"].items():
        domain = configured.copy()
        if settings.run.smoke and name == "n_estimators":
            domain = {"low": 8, "high": 24, "step": 8}
        if name in {"n_estimators", "num_leaves", "min_child_samples"}:
            choices[name] = trial.suggest_int(name, **domain)
        else:
            choices[name] = trial.suggest_float(name, **domain)
    return {**settings.base_parameters, **choices, "subsample_freq": int(choices["subsample"] < 1.0)}


def build_fit(settings: Settings, parameters: dict, features: np.ndarray, target: np.ndarray):
    """Fit a deterministic LightGBM classifier with the Phase 1 constructor."""
    name = settings.config["model"]
    model = make_model(name, parameters, settings.seed, None, settings.threads)
    fit_model(name, model, features, target, None, None)
    return model


def objective(settings: Settings, folds: list[Fold], trial: optuna.Trial) -> float:
    """Optimize unweighted mean macro F1 over all original validation folds."""
    params = trial_parameters(settings, trial)
    rows = []
    for fold in folds:
        model = build_fit(settings, params, fold.train_x, fold.train_y)
        predicted, probabilities = predict(settings.config["model"], model, fold.val_x)
        aggregate, per_class = score(fold.val_y, predicted, probabilities)
        rows.append({"fold": fold.index, **aggregate, "macro_auprc": macro_auprc(fold.val_y, probabilities),
                     "per_class": per_class})
    mean = float(np.mean([row["macro_f1"] for row in rows]))
    trial.set_user_attr("effective_parameters", params)
    trial.set_user_attr("fold_metrics", rows)
    trial.set_user_attr("macro_f1_std", float(np.std([row["macro_f1"] for row in rows], ddof=1)))
    logging.info("Trial %d mean macro F1 %.4f", trial.number, mean)
    return mean


def study_at(settings: Settings, trial_number: int = 0) -> optuna.Study:
    """Use persistent SQLite and seed the sampler per trial for resumability."""
    filename = settings.run.path("study/optuna.sqlite3").as_posix()
    sampler = optuna.samplers.TPESampler(seed=settings.seed + trial_number,
                                       n_startup_trials=settings.config["startup_trials"])
    return optuna.create_study(study_name="lightgbm_strong_oversampling", direction="maximize",
                               storage=f"sqlite:///{filename}", sampler=sampler, load_if_exists=True)


def save_trials(settings: Settings, study: optuna.Study) -> None:
    """Export both a flat trial table and structured per-fold diagnostics."""
    rows = []
    fold_rows = []
    for trial in study.trials:
        attrs = trial.user_attrs
        rows.append({"trial": trial.number, "state": trial.state.name, "macro_f1_mean": trial.value,
                     "macro_f1_std": attrs.get("macro_f1_std"),
                     "duration_seconds": trial.duration.total_seconds() if trial.duration else None,
                     **trial.params})
        fold_rows.extend({"trial": trial.number, **row} for row in attrs.get("fold_metrics", []))
    pd.DataFrame(rows).to_csv(settings.run.path("metrics/trials.csv"), index=False)
    settings.save_json("metrics/trial_folds.json", rows=fold_rows)


def tune(settings: Settings, x_train: pd.DataFrame, y_train: np.ndarray) -> None:
    """Run the fixed search budget and freeze the winner before holdout scoring."""
    study = study_at(settings)
    current = study.user_attrs.get("signature")
    if current is None:
        if study.trials:
            raise ValueError("Existing study contains unsigned trials")
        study.set_user_attr("signature", settings.signature)
    elif current != settings.signature:
        raise ValueError("Existing Optuna study belongs to a different search protocol")
    for trial in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        # The CLI holds an exclusive run lock, so RUNNING indicates an interrupted worker.
        study.tell(trial.number, state=TrialState.FAIL)
    complete = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    waiting = study.get_trials(states=(TrialState.WAITING,))
    if not waiting and not any(trial.params == anchor(settings) for trial in complete):
        study.enqueue_trial(anchor(settings))
    if len(complete) < settings.budget:
        folds = prepare_folds(settings, x_train, y_train)
        settings.save_json("metrics/cv_splits.json", folds=[
            {"fold": fold.index, "train": fold.train_rows, "validation": fold.validation_rows,
             "augmented_class_counts": np.bincount(fold.train_y, minlength=3).tolist()} for fold in folds])
        while len(complete) < settings.budget:
            waiting = study.get_trials(states=(TrialState.WAITING,))
            next_number = waiting[0].number if waiting else len(study.trials)
            study = study_at(settings, next_number)
            study.optimize(lambda trial: objective(settings, folds, trial), n_trials=1)
            complete = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    winner = min(complete, key=lambda trial: (-trial.value, trial.number))
    reference = next((trial for trial in complete if trial.params == anchor(settings)), None)
    if reference is None:
        raise ValueError("The unchanged Phase 2 parameter anchor did not complete")
    save_trials(settings, study)
    selection = {"trial": winner.number, "cv_macro_f1": winner.value,
                 "cv_macro_f1_std": winner.user_attrs["macro_f1_std"],
                 "parameters": winner.user_attrs["effective_parameters"],
                 "anchor_trial": reference.number, "anchor_cv_macro_f1": reference.value,
                 "completed_trials": len(complete)}
    frozen = settings.run.path("metrics/frozen_selection.json")
    if frozen.exists():
        previous = settings.load_json("metrics/frozen_selection.json")
        if previous != {"signature": settings.signature, **selection}:
            raise ValueError("A different frozen selection already exists")
    else:
        settings.save_json("metrics/frozen_selection.json", **selection)


def evaluate(settings: Settings, data: pd.DataFrame, target: pd.Series, rows: dict) -> None:
    """Refit the locked parameters on original training rows and score both holdouts."""
    chosen = settings.load_json("metrics/frozen_selection.json")
    real = data.loc[rows["train"]]
    actual = target.loc[rows["train"]].to_numpy()
    start = perf_counter()
    processor = make_preprocessor(settings.pre).fit(real)
    augmented = resample(settings, real, actual, 0)
    model = build_fit(settings, chosen["parameters"], processor.transform(augmented.frame), augmented.target)
    training_seconds = perf_counter() - start
    buffer = BytesIO()
    joblib.dump({"signature": settings.signature, "trial": chosen["trial"], "preprocessor": processor,
                 "model": model, "parameters": chosen["parameters"]}, buffer, compress=3)
    atomic_bytes(settings.run.path("checkpoints/lightgbm_optuna.joblib"), buffer.getvalue())
    results = []
    for name in ("validation", "test"):
        x = data.loc[rows[name]]
        y = target.loc[rows[name]].to_numpy()
        predicted, probabilities = predict(settings.config["model"], model, processor.transform(x))
        aggregate, per_class = score(y, predicted, probabilities)
        results.append({"split": name, **aggregate, "macro_auprc": macro_auprc(y, probabilities),
                        "per_class": per_class})
        out = pd.DataFrame(probabilities, index=x.index, columns=PROBABILITY_COLUMNS)
        out.insert(0, "predicted_severity", [CLASSES[label] for label in predicted])
        out.insert(0, "true_severity", [CLASSES[label] for label in y])
        out.to_csv(settings.run.path(f"predictions/{name}.csv"), index_label="raw_row_index")
    settings.save_json("metrics/evaluation.json", results=results, trial=chosen["trial"], training_seconds=training_seconds,
                       augmented_class_counts=np.bincount(augmented.target, minlength=3).tolist())


def execute(stage: str, run: Phase3Run) -> None:
    """Run the selected stage under an exclusive local run lock."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with FileLock(run.path("study/run.lock"), timeout=0):
        data, target, rows, split_signature = phase2_splits(Phase2Run(run.smoke))
        settings = Settings.load(run, split_signature)
        with threadpool_limits(limits=settings.threads):
            if stage in {"phase3", "phase3-tune"}:
                if run.path("metrics/protocol.json").exists():
                    settings.load_json("metrics/protocol.json")
                settings.save_json("metrics/protocol.json", tuning=settings.config, split_signature=split_signature,
                                   ratio=settings.ratio, folds=settings.folds, seed=settings.seed,
                                   base_parameters=settings.base_parameters, smoke=run.smoke)
                tune(settings, data.loc[rows["train"]], target.loc[rows["train"]].to_numpy())
            if stage in {"phase3", "phase3-evaluate"}:
                evaluate(settings, data, target, rows)
            if stage in {"phase3", "phase3-report"}:
                from src.phase3.reporting import report

                report(settings)

