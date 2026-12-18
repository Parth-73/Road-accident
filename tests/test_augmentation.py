"""Tests for the training-only augmentation interface and integrity checks."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.common import Run
from src.feature_engineering import AccidentFeatures, INCLUDED
pytest.importorskip("imblearn")

from src.phase2.augmentation import COUNT, augment, desired_counts, primitive_features
from src.phase2 import experiment
from src.phase2.experiment import Experiment, Phase2Run
from src.phase2.quality import domain_violations
from src.preprocessing import make_preprocessor


@pytest.fixture
def input_data():
    """Construct a small, valid training partition with uneven class counts."""
    y = np.repeat([0, 1, 2], [20, 5, 4])
    frame = pd.DataFrame({name: ["observed"] * len(y) for name in INCLUDED})
    frame["Day_of_week"] = ["Monday", "Saturday", "Sunday"] * 9 + ["Tuesday", "Friday"]
    frame["Time"] = ["23:40:00", "01:05:00", "03:30:00"] * 9 + ["00:03:00", "22:07:00"]
    frame[COUNT] = np.resize([1, 2, 4, 7], len(y))
    frame.loc[22, "Time"] = np.nan
    frame.loc[25, COUNT] = np.nan
    frame["Casualty_severity"] = "excluded"
    return frame, y


def test_targets_round_up_and_never_down(input_data):
    _, y = input_data
    assert desired_counts(y, {"serious": .35, "fatal": .12}) == {0: 20, 1: 7, 2: 4}
    with pytest.raises(ValueError):
        desired_counts(y, {"serious": 1.1, "fatal": .10})


@pytest.mark.parametrize("method", ["random_oversampling", "smotenc", "smotenc_weighted"])
def test_reproducible_minority_only_valid_inputs(input_data, method):
    x, y = input_data
    pre = Run().config("preprocessing")
    ratio = {"serious": .75, "fatal": .5}
    a = augment(x, y, method, ratio, pre, 42)
    b = augment(x, y, method, ratio, pre, 42)
    pd.testing.assert_frame_equal(a.frame, b.frame)
    np.testing.assert_array_equal(a.target, b.target)
    pd.testing.assert_frame_equal(a.frame.iloc[:len(x)], x[INCLUDED])
    np.testing.assert_array_equal(a.target[:len(y)], y)
    assert np.bincount(a.target).tolist() == [20, 15, 10]
    assert set(a.target[len(y):]) == {1, 2}
    assert list(a.frame) == INCLUDED
    added = a.added.reset_index(drop=True)
    source = primitive_features(x, pre["placeholders"])
    generated = primitive_features(added, pre["placeholders"])
    assert not domain_violations(source, generated, source, added).any()
    engineered = AccidentFeatures(pre["placeholders"]).fit_transform(added)
    np.testing.assert_allclose(engineered["hour_sin"], np.sin(2 * np.pi * generated["hour"] / 24))
    assert (engineered["weekend"] == engineered["Day_of_week"].isin(["saturday", "sunday"])).all()
    if method == "random_oversampling":
        assert pd.MultiIndex.from_frame(added.fillna("<missing>")).isin(
            pd.MultiIndex.from_frame(x[INCLUDED].fillna("<missing>"))).all()


def test_validation_only_levels_are_absent_from_resampling_and_encoder(input_data):
    x, y = input_data
    pre = Run().config("preprocessing")
    x["Weather_conditions"] = "Normal"
    holdout = x.iloc[:1].copy()
    holdout["Weather_conditions"] = "holdout-only"
    augmented = augment(x, y, "smotenc", {"serious": .5, "fatal": .5}, pre, 42)
    assert "holdout-only" not in augmented.frame["Weather_conditions"].values
    processor = make_preprocessor(pre).fit(x)
    assert all("holdout-only" not in name for name in processor["encode"].get_feature_names_out())
    assert processor.transform(holdout).shape[0] == 1
    assert holdout.iloc[0]["Weather_conditions"] == "holdout-only"


def test_phase2_uses_saved_assignments_and_its_own_paths(input_data, monkeypatch):
    x, y = input_data
    x = pd.concat([x] * 5, ignore_index=True)
    y = np.tile(y, 5)
    rows = {"train": list(range(116)), "validation": list(range(116, 131)), "test": list(range(131, 145))}

    def saved(phase1):
        assert type(phase1) is Run and not phase1.smoke
        return x, pd.Series(y), rows, "frozen-split-hash"

    monkeypatch.setattr(experiment, "load_splits", saved)
    full = Experiment.load(Phase2Run(False))
    assert full.x_train.index.tolist() == rows["train"]
    assert full.x_val.index.tolist() == rows["validation"]
    _, _, smoke, _ = experiment.phase2_splits(Phase2Run(True))
    all_smoke = sorted(sum(smoke.values(), []))
    assert all_smoke == rows["train"]
    assert Phase2Run(True).base != Run(True).base


def test_cross_validation_keeps_outer_fold_and_mlp_stop_rows_out_of_augmentation(input_data, monkeypatch):
    x, y = input_data
    x = pd.concat([x] * 5, ignore_index=True)
    y = np.tile(y, 5)

    phase = Experiment(Phase2Run(True), Run().config("preprocessing"),
                       Run().config("baselines"), Run().config("augmentation"), "test", x, y, x.iloc[:3], y[:3])
    calls = {}
    monkeypatch.setattr(phase, "checked_json", lambda where: None)
    monkeypatch.setattr(phase, "save_json", lambda where, payload: None)

    def resample(real, target, strategy, ratio, offset):
        calls["fit_rows"] = set(real.index)
        assert calls["fit_rows"]
        np.testing.assert_array_equal(target, y[real.index])
        return SimpleNamespace(target=target)

    def fit(current, name, strategy, real, data, inner):
        assert set(real.index) == calls["fit_rows"]
        calls["stop_rows"] = set(inner[0].index)
        assert calls["fit_rows"].isdisjoint(calls["stop_rows"])
        return FittedPreprocessor(), None, None, None

    class FittedPreprocessor:
        def transform(self, outer):
            outside = set(outer.index)
            assert outside.isdisjoint(calls["fit_rows"] | calls["stop_rows"])
            assert outside | calls["fit_rows"] | calls["stop_rows"] == set(x.index)
            return y[outer.index]

    monkeypatch.setattr(phase, "augment", resample)
    monkeypatch.setattr(experiment, "fit", fit)
    monkeypatch.setattr(experiment, "predict", lambda name, model, values: (values, np.eye(3)[values]))
    rows = experiment.cross_validate(phase, "mlp", "smotenc", "moderate")
    assert len(rows) == 2 and all(row["early_stop_rows"] > 0 for row in rows)

def test_macro_auprc_for_a_perfect_three_class_prediction():
    y = np.array([0, 1, 2, 0, 1, 2])
    assert experiment.macro_auprc(y, np.eye(3)[y]) == pytest.approx(1.0)
