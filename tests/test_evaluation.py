"""Unit tests for scientific evaluation metrics and AMS calculations."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluate import (
    compute_ams,
    compute_ams_from_predictions,
    compute_signal_background_yields,
    evaluate_classifier,
    sweep_ams_thresholds,
)


def test_compute_ams_zero_signal_returns_zero() -> None:
    assert compute_ams(s=0.0, b=100.0, br=10.0) == 0.0


def test_compute_ams_matches_closed_form() -> None:
    s, b, br = 50.0, 200.0, 10.0
    expected = np.sqrt(2.0 * ((s + b + br) * np.log(1.0 + s / (b + br)) - s))
    assert compute_ams(s=s, b=b, br=br) == pytest.approx(expected, rel=1e-12)


def test_compute_ams_rejects_negative_yields_or_nonpositive_br() -> None:
    with pytest.raises(ValueError):
        compute_ams(s=-1.0, b=10.0)
    with pytest.raises(ValueError):
        compute_ams(s=10.0, b=-0.5)
    with pytest.raises(ValueError):
        compute_ams(s=10.0, b=10.0, br=0.0)


def test_compute_signal_background_yields_and_scaling() -> None:
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])
    weights = np.array([0.5, 0.2, 1.5, 3.0])

    s, b = compute_signal_background_yields(y_true, y_pred, weights, weight_scale=2.0)
    assert s == pytest.approx(1.0)
    assert b == pytest.approx(3.0)

    ams = compute_ams_from_predictions(y_true, y_pred, weights, weight_scale=2.0)
    assert ams == pytest.approx(compute_ams(1.0, 3.0))


def test_sweep_ams_thresholds_and_evaluate_classifier() -> None:
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_prob = np.array([0.9, 0.8, 0.7, 0.2, 0.4, 0.1])
    weights = np.array([1.0, 1.0, 2.0, 2.0, 1.0, 2.0])

    sweep = sweep_ams_thresholds(
        y_true, y_prob, weights, thresholds=np.array([0.3, 0.75, 0.95])
    )
    assert len(sweep) == 3
    assert set(sweep.columns) >= {"threshold", "s", "b", "ams", "weighted_f1"}

    res = evaluate_classifier("DummyModel", y_true, y_prob, weights, threshold=0.75)
    assert res["model"] == "DummyModel"
    assert res["confusion_matrix"].shape == (2, 2)
    assert res["ams"] == pytest.approx(compute_ams(2.0, 0.0))
    assert "Background (b)" in res["classification_report"]
    assert "Signal (s)" in res["weighted_classification_report"]
