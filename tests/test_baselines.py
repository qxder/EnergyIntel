"""Offline safeguards for causal windows, group splits and alarm accounting."""

import numpy as np
import pandas as pd
import pytest

from energyintel.evaluation import alarm_runs, binary_metrics, event_metrics
from energyintel.experiments import RobustZ, fit_baseline
from energyintel.features import assert_isolation, window_features


def test_window_uses_only_current_and_prior_observations():
    base = pd.Timestamp("2020-01-01")
    frame = pd.DataFrame({
        "timestamp": base + pd.to_timedelta([0, 1, 2, 3, 9, 10, 11], unit="s"),
        "class": [0, 0, 1, 1, 0, 0, 1], "P-TPT": [1, np.nan, 5, 100, 2, 3, 4],
        "state": [1] * 7,
    })
    products = window_features(frame, ["P-TPT"], {0: "normal", 1: "anomaly"},
                               [3], 1, 1, 0.9)[3]
    assert products["timestamp"].dt.second.tolist() == [2, 3, 11]
    assert products["P-TPT__mean"].iloc[0] == pytest.approx((1 + 1 + 5) / 3)
    assert products["P-TPT__missing"].iloc[0] == pytest.approx(1 / 3)
    assert products["P-TPT__mean"].iloc[-1] == pytest.approx(3.0)
    assert products["label"].tolist() == [1, 1, 1]
    assert all(name not in products for name in ("state", "class"))
    perturbed = frame.copy()
    perturbed.loc[3, "P-TPT"] = 400
    updated = window_features(perturbed, ["P-TPT"], {0: "normal", 1: "anomaly"},
                              [3], 1, 1, 0.9)[3]
    pd.testing.assert_series_equal(products.iloc[0], updated.iloc[0])


def test_impossible_values_are_missing_before_aggregation():
    frame = pd.DataFrame({"timestamp": pd.date_range("2020", periods=2, freq="s"),
                          "class": [0, 0], "P-PDG": [-1.180116e42, 10_000_000]})
    result = window_features(frame, ["P-PDG"], {0: "normal"}, [2], 1, 0, 0.75)[2]
    assert result["P-PDG__mean"].tolist() == [10_000_000]
    assert result["P-PDG__missing"].tolist() == [0.5]


@pytest.mark.parametrize(("key", "value"), [("well", "A"), ("path", "a"), ("series_sha256", "abc")])
def test_isolation_rejects_overlap(key, value):
    train = {"well": "A", "path": "a", "series_sha256": "abc"}
    test = {"well": "B", "path": "b", "series_sha256": "def"}
    assert_isolation({"train": [train], "test": [test]})
    with pytest.raises(ValueError, match=key):
        assert_isolation({"train": [train], "test": [{**test, key: value}]})


def test_alarm_gap_resets_persistence():
    state, start = alarm_runs(np.array([0, 30, 90, 120]), np.ones(4, dtype=bool), 30, 2)
    assert state.tolist() == [False, True, False, True]
    assert start.tolist() == [1, 3]


def example_trace():
    start = pd.Timestamp("2020-01-01")
    frame = pd.DataFrame({
        "instance": ["i"] * 6, "well": ["A"] * 6, "source": ["real"] * 6,
        "timestamp": start + pd.to_timedelta([0, 30, 60, 90, 120, 150], unit="s"),
        "label": [0, 0, 1, 1, 1, -1], "score": [0, 1, 0, 1, 1, 0],
    })
    events = [{"path": "i", "well": "A", "event": 2, "onset": "2020-01-01T00:01:00",
               "steady_onset": None, "phases": {"normal": 3600}}]
    return frame, events


def test_metrics_event_delay_and_false_alarm():
    frame, events = example_trace()
    window = binary_metrics(frame["label"].to_numpy(), frame["score"].to_numpy(), 0.5)
    assert [window[key] for key in ["tn", "fp", "fn", "tp"]] == [1, 1, 1, 2]
    assert window["unlabeled_windows"] == 1
    metrics, cases, _ = event_metrics(frame, events, 0.5, 30, 1)
    assert metrics["detected_events"] == 1
    assert metrics["median_delay_s"] == 30
    assert metrics["false_alarms_per_normal_hour"] == 1
    assert metrics["pre_onset_false_alarms"] == 1
    assert cases[0]["alarm_durations_seconds"] == [30, 60]


def test_baseline_uses_only_training_for_preprocessor(tmp_path):
    import joblib
    from datetime import datetime, timezone

    validation, events = example_trace()
    validation["sensor__mean"] = [1000, 1001, 1002, 1003, 1004, 1005]
    train = validation.assign(label=[0, 0, 0, 1, 1, 1],
                              sensor__mean=[1, 2, 3, 400, 500, 600])
    manifest = {"feature_columns": ["sensor__mean"], "split": {"validation": events},
                "config": {"max_fit_windows": 100, "seed": 42, "step_seconds": 30,
                           "alarm_persistence": [1, 2]}}
    run = tmp_path / "run"
    fit_baseline(run, tmp_path, manifest, train, validation, RobustZ(), "robust_z",
                 60, "60-robust_z", datetime.now(timezone.utc))
    fitter = joblib.load(tmp_path / "models/run/60-robust_z.joblib")
    assert fitter["preprocessor"].statistics_.tolist() == [2.0]
    assert fitter["estimator"].center.tolist() == [2.0]
    assert (run / "60-robust_z.json").exists()
