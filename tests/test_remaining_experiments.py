"""Executable contracts for the later experimental phases."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.calibration import conformal_quantile, fit_calibrator, measure_calibration, transform
from src.external_validation import harmonize
from src.feature_engineering import INCLUDED
from src.losses import effective_weights, focal_loss
from src.robustness import GROUPS, mask
from src.statistics import paired_bootstrap
from src.study.decision import COST, decide, select_thresholds


def test_focal_gamma_zero_reproduces_weighted_cross_entropy_and_gradient():
    raw = torch.tensor([[2., 1., 0.], [-1., 0., 1.], [-1., 1., 0.]], requires_grad=True)
    labels = torch.tensor([0, 2, 2])
    weights = torch.tensor([1., 2., 3.])
    expected = torch.nn.functional.cross_entropy(raw, labels, weight=weights)
    actual = focal_loss(raw, labels, 0., weights)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, raw, retain_graph=True)[0],
                               torch.autograd.grad(expected, raw)[0])
    assert effective_weights(np.array([0, 0, 0, 1, 1, 2]), .99)[2] > 1.


def test_threshold_competition_respects_fatal_floor():
    probabilities = np.array([[.65, .28, .07], [.15, .50, .35], [.32, .18, .50]])
    assert decide(probabilities, [.3, .2, .8]).tolist() == [0, 1, 0]
    assert decide(probabilities[:1], cost=COST).tolist() == [1]
    impossible = select_thresholds(np.array([0,1,2]), np.tile([.2,.2,.6], (3,1)), [.1,.2,.8], .95)
    assert impossible is None


def test_mask_keeps_identity_and_unrelated_inputs():
    source = pd.DataFrame({key: [1, 2, 3, 4] for key in INCLUDED}, index=[21,22,23,24])
    altered = mask(source, 42, groups=("time",))
    pd.testing.assert_frame_equal(altered.drop(columns=GROUPS["time"]), source.drop(columns=GROUPS["time"]))
    assert altered[GROUPS["time"]].isna().all().all()
    pd.testing.assert_frame_equal(mask(source, 42, rate=.3), mask(source, 42, rate=.3))
    assert not source.isna().any().any()


def test_calibration_and_small_sample_conformal():
    y = np.array([0,1,2,0,1,2])
    p = np.eye(3)[y]*.7 + .1
    assert measure_calibration(y, p, 10)["ece"] == pytest.approx(.2)
    sigmoid = fit_calibrator("sigmoid", y, p)
    np.testing.assert_allclose(transform("sigmoid", sigmoid, p).sum(1), 1)
    assert conformal_quantile(y, p, .01) == 1


def test_identical_paired_predictions_have_zero_difference():
    y = np.array([0,0,1,1,2,2])
    predicted = np.array([0,1,1,0,2,2])
    difference = [row for row in paired_bootstrap(y,predicted,predicted,32)
                  if row["comparison"] == "paired_difference"]
    assert all(row["estimate"] == row["lower95"] == row["upper95"] == 0 for row in difference)


def test_harmonization_excludes_outcome_columns_and_maps_unknowns():
    sample = pd.DataFrame({"light_conditions":[9], "weather_conditions":[2], "road_surface_conditions":[2],
                           "day_of_week":[1], "time":["00:00"], "number_of_vehicles":[2],
                           "number_of_casualties":[18], "collision_severity":[1]})
    output = harmonize(sample, uk=True)
    assert set(output) == {"light","weather","surface","weekday","hour_sin","hour_cos","vehicles"}
    assert output.loc[0,"weekday"] == "sunday"
    assert output.loc[0,"weather"] == "rain"
    assert pd.isna(output.loc[0,"light"])
    assert output.loc[0,"hour_cos"] == 1


def test_api_rejects_outcome_and_handles_missing_values(monkeypatch):
    from fastapi.testclient import TestClient
    from src import api

    class MockModel:
        def probabilities(self, frame):
            assert list(frame.columns) == INCLUDED
            return np.tile([.6,.3,.1], (len(frame),1))
    monkeypatch.setattr(api, "artifacts", lambda: (MockModel(), {"key":"test", "categories":{}}))
    client = TestClient(api.app)
    assert client.get("/health").json()["status"] == "ready"
    assert client.post("/predict", json={"Accident_severity": "Fatal Injury"}).status_code == 422
    assert client.post("/predict", json={"Time":"25:00:00"}).status_code == 422
    output = client.post("/predict", json={}).json()
    assert output["predicted_severity"] == "Slight Injury"
    assert len(output["missing_inputs"]) == len(INCLUDED)

