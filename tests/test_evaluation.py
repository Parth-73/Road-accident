"""Verify prediction column alignment and rare-class metric edge cases."""
import numpy as np
import pytest

from src.evaluate import align_probabilities, score
from src.train import class_weights


def test_probability_alignment():
    probs = align_probabilities(np.array([[.6, .3, .1]]), np.array([2, 0, 1]))
    np.testing.assert_allclose(probs, [[.3, .1, .6]])
    with pytest.raises(ValueError, match="class order"):
        align_probabilities(np.array([[.5, .5]]), np.array([0, 1]))
    with pytest.raises(ValueError, match="row sums"):
        align_probabilities(np.array([[.5, .5, .5]]), np.array([0, 1, 2]))


def test_perfect_scores_and_undefined_precision():
    target = np.array([0, 1, 2])
    overall, details = score(target, target, np.eye(3))
    assert overall["macro_f1"] == overall["auroc"] == overall["fatal_recall"] == 1
    assert [row["support"] for row in details] == [1, 1, 1]
    overall, details = score(target, np.zeros(3, dtype=int), np.tile([1, 0, 0], (3, 1)))
    assert overall["fatal_recall"] == 0
    assert overall["balanced_accuracy"] == pytest.approx(1 / 3)
    assert details[2]["undefined_metrics"] == "precision"
    assert "MCC" in overall["undefined_metrics"]


def test_training_weights_balance_total_weight_per_class():
    target = np.array([0, 0, 0, 1, 1, 2])
    assert class_weights(target, "standard") is None
    assert class_weights(target, "class_weighted") == {0: 2 / 3, 1: 1, 2: 2}

