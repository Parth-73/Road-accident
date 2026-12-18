"""Regression checks for fixed trial parameters, fold isolation and study resumption."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

optuna = pytest.importorskip("optuna")
pytest.importorskip("imblearn")

from src.feature_engineering import INCLUDED
from src.phase3 import search


@pytest.fixture
def settings(tmp_path):
    """Construct temporary Phase 3 settings without requiring dataset artifacts."""
    class TemporaryRun(search.Phase3Run):
        @property
        def base(self) -> Path:
            return tmp_path

    run = TemporaryRun(True)
    return search.Settings(run, run.config("optimization"), run.config("preprocessing"),
                           {"serious": .75, "fatal": .35},
                           {"objective": "multiclass", "n_estimators": 8,
                            "learning_rate": .05, "num_leaves": 31},
                           "test-protocol", 42, 1, 2)


def test_anchor_preserves_phase2_parameters_and_disables_bagging(settings):
    params = search.anchor(settings)
    effective = search.trial_parameters(settings, optuna.trial.FixedTrial(params))
    assert all(effective[key] == value for key, value in settings.base_parameters.items())
    assert effective["subsample"] == 1.0 and effective["subsample_freq"] == 0
    tuned = search.trial_parameters(settings, optuna.trial.FixedTrial({**params, "subsample": .8}))
    assert tuned["subsample_freq"] == 1


def test_fold_preprocessing_and_augmentation_see_only_their_training_rows(settings, monkeypatch):
    y = np.repeat([0, 1, 2], [40, 20, 10])
    x = pd.DataFrame({name: ["observed"] * len(y) for name in INCLUDED}, index=range(100, 170))
    x["Time"] = "17:02:00"
    x["Number_of_vehicles_involved"] = 2
    seen = []
    original = search.make_preprocessor

    class RecordingProcessor:
        def fit(self, rows):
            seen.append(set(rows.index))
            self.processor = original(settings.pre).fit(rows)
            return self

        def transform(self, rows):
            return self.processor.transform(rows)

    monkeypatch.setattr(search, "make_preprocessor", lambda config: RecordingProcessor())
    original_resample = search.resample

    def record_augmentation(settings, rows, target, offset):
        assert set(rows.index) == seen[-1]
        np.testing.assert_array_equal(target, y[rows.index - 100])
        return original_resample(settings, rows, target, offset)

    monkeypatch.setattr(search, "resample", record_augmentation)
    folds = search.prepare_folds(settings, x, y)
    assert len(folds) == 2
    for fold, fitted in zip(folds, seen):
        assert fitted == set(fold.train_rows)
        assert fitted.isdisjoint(fold.validation_rows)
        assert fitted | set(fold.validation_rows) == set(x.index)
        assert np.bincount(fold.train_y).tolist() == [20, 15, 7]
        assert len(fold.val_y) == 35


def test_persistent_study_retries_interrupted_anchor_and_keeps_the_winner(settings, monkeypatch):
    settings.config["smoke_trials"] = 2
    study = search.study_at(settings)
    study.set_user_attr("signature", settings.signature)
    study.enqueue_trial(search.anchor(settings))
    interrupted = study.ask()
    assert interrupted.number == 0

    monkeypatch.setattr(search, "prepare_folds", lambda *_: [])

    def evaluate_trial(settings, folds, trial):
        trial.set_user_attr("effective_parameters", search.trial_parameters(settings, trial))
        trial.set_user_attr("macro_f1_std", 0.01)
        trial.set_user_attr("fold_metrics", [])
        return .4 + .01 * trial.number

    monkeypatch.setattr(search, "objective", evaluate_trial)
    for _ in range(2):
        search.tune(settings, pd.DataFrame(), np.array([]))
    frozen = settings.load_json("metrics/frozen_selection.json")
    assert frozen["anchor_trial"] == 1
    assert frozen["trial"] == 2 and frozen["completed_trials"] == 2
    states = [trial.state.name for trial in search.study_at(settings).trials]
    assert states == ["FAIL", "COMPLETE", "COMPLETE"]
    with pytest.raises(ValueError, match="different search protocol"):
        search.tune(replace(settings, signature="changed"), pd.DataFrame(), np.array([]))

