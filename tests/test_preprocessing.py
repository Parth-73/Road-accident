"""Regression tests for the split and assessment preprocessing protocol."""
import numpy as np
import pandas as pd
import pytest

from src.common import Run
from src.feature_engineering import INCLUDED, AccidentFeatures, encode_target
from src.preprocessing import make_preprocessor, split_rows


def test_target_order_and_bad_labels():
    assert encode_target(pd.Series([" Fatal injury ", "slight injury", "SERIOUS injury"])).tolist() == [2, 0, 1]
    with pytest.raises(ValueError, match="Invalid target"):
        encode_target(pd.Series(["other"]))


def test_split_is_reproducible_disjoint_and_stratified():
    config = Run().config("preprocessing")
    target = pd.Series([0] * 150 + [1] * 30 + [2] * 20, index=range(500, 700))
    rows = split_rows(target, config)
    assert rows == split_rows(target, config)
    assert [len(rows[name]) for name in ("train", "validation", "test")] == [140, 30, 30]
    combined = [index for partition in rows.values() for index in partition]
    assert sorted(combined) == list(target.index)
    for partition in rows.values():
        assert (target.loc[partition].value_counts(normalize=True) - target.value_counts(normalize=True)).abs().max() < .02


def test_temporal_cleaning_and_fitted_training_medians():
    config = Run().config("preprocessing")
    frame = pd.DataFrame({name: [" Unknown ", np.nan, "other"] for name in INCLUDED})
    frame["Time"] = ["00:00:00", "13:45:00", "25:00:00"]
    frame["Day_of_week"] = [" Saturday ", "Monday", "NA"]
    frame["Number_of_vehicles_involved"] = [2, 4, -10]
    frame["Driving_experience"] = ["No Licence", " 1-2yr ", "new"]
    features = AccidentFeatures(config["placeholders"]).fit_transform(frame)
    assert features["daypart"].iloc[:2].tolist() == ["night", "afternoon"]
    assert features["weekend"].iloc[:2].tolist() == [1, 0]
    assert features["Driving_experience_status"].iloc[0] == "no licence"
    assert np.isnan(features["hour"].iloc[2])
    assert np.isnan(features["Number_of_vehicles_involved"].iloc[2])
    assert np.isclose(features["hour_cos"].iloc[0], 1)
    pipeline = make_preprocessor(config)
    train = pipeline.fit_transform(frame.iloc[:2])
    unseen = pipeline.transform(frame.iloc[2:])
    assert unseen.shape == (1, train.shape[1])
    assert unseen[0, 0] == 3
    native = make_preprocessor(config, native=True).fit(frame.iloc[:2])
    assert native.transform(frame.iloc[2:])["categorical__Driving_experience"].iloc[0] == "new"

