import numpy as np
import pandas as pd
import pytest

from energyintel.crosswell import Scored, choose, columns_for, intersections
from energyintel.crosswell_alarm import alarm_state
from energyintel.crosswell_data import group_components, make_groups, overlap_pair, verify_folds
from energyintel.crosswell_diagnostics import sweep
from energyintel.crosswell_report import bootstrap, slice_metrics


def row(well, event=1, fingerprint=None):
    return {"well": well, "path": f"{well}.parquet", "series_sha256": fingerprint or well,
            "event": event, "onset": "2020-01-01T00:01:00" if event else None, "rows": 120,
            "phases": {"normal": 60}, "sensors": {
                "P-A": {"finite": 120 if well == "A" else 40, "outside_declared_domain": 0},
                "P-B": {"finite": 20 if well == "A" else 120, "outside_declared_domain": 0}}}


def test_train_features_ablation_and_coverage():
    cfg = {"max_sensors": 1, "common_min_sensor_coverage": .5, "common_min_well_share": .7}
    rows = [row("A")]
    assert columns_for(rows, ["P-A", "P-B"], "M2", cfg) == ["P-A__missing"]
    assert columns_for(rows, ["P-A", "P-B"], "M3", cfg) == [
        "P-A__mean", "P-A__std", "P-A__min", "P-A__max", "P-A__last", "P-A__delta"]
    assert all(not c.endswith("__missing") for c in columns_for(rows, ["P-A", "P-B"], "M1", cfg))


def test_group_plan_has_isolated_transitive_duplicate_series():
    rows = [row(x) for x in "ABCDEFGH"]
    outer = make_groups(rows, 4, 42)
    plan = {"folds": []}
    for test in outer:
        training = sorted(set("ABCDEFGH") - set(test))
        inner = [{"validation": training[i:i+2], "train": training[:i] + training[i+2:]}
                 for i in (0, 2, 4)]
        plan["folds"].append({"train": training, "test": test, "inner": inner})
    verify_folds(rows, plan)
    plan["folds"][0]["inner"][0]["train"].append(outer[0][0])
    with pytest.raises(ValueError, match="Inner/outer"):
        verify_folds(rows, plan)
    groups = group_components([row("A", fingerprint="x"), row("B", fingerprint="x"),
                              row("B", fingerprint="y"), row("C", fingerprint="y")])
    assert len(set(groups)) == 1


def test_preexisting_alarm_is_not_a_strict_event_hit():
    time = pd.date_range("2020-01-01", periods=5, freq="30s")
    frame = pd.DataFrame({"instance": "A.parquet", "well": "A", "timestamp": time,
                          "label": [-1, 0, 1, 1, 1], "score": .9})
    s = Scored(frame, [row("A"), row("B"), row("C", event=0)], {"step": 30})
    metrics, active, triggers, _ = s.evaluate(.8, 1)
    assert metrics == {"strict": 0, "macro": 0, "fah": 0, "occupancy": 1}
    assert active.all() and triggers.sum() == 1
    totals, overlap = intersections([int(time[0].timestamp())], [int(time[-1].timestamp()) + 30],
                                    np.array([[1577836800, 1577836860, 0],
                                              [1577836860, 1577836950, 1]]), 60)
    assert totals == {0: 60, 1: 90, -1: 0}
    assert overlap == 1577836919


def test_future_scores_cannot_change_current_alarm_state():
    score = np.array([.85, .9, .6, .5, .4])
    reset = np.array([True, False, False, False, False])
    before, _ = alarm_state(score, reset, .8, 2, .7, 2)
    score[3:] = .99
    after, _ = alarm_state(score, reset, .8, 2, .7, 2)
    assert np.array_equal(before[:3], after[:3])


def test_no_positive_feasible_policy_is_reported_without_relaxing_caps():
    grid = [{"macro": .9, "fah": .4, "occupancy": .3, "threshold": .5, "k": 1}]
    assert choose(grid, .3, .1)["feasible"] is False


def test_overlap_uses_common_time_and_does_not_infer_unknown_labels():
    x = pd.DataFrame({"timestamp": [10, 11, 12], "class": [0, 0, 1], "p": [5, 6, 7]})
    y = pd.DataFrame({"timestamp": [11, 12, 13], "class": [np.nan, 0, 1], "p": [6, 7, 8]})
    found = overlap_pair(x, y, ["p"])
    assert found["exact_sensor_seconds"] == 2
    assert found["confirmed_repeat_seconds"] == 0
    assert found["conflicting_label_seconds"] == 1
    assert sweep([(0, 3, 0), (1, 2, 2)]) == {(0,): 2, (0, 2): 1}


def test_bootstrap_excludes_undefined_wells():
    v = [0.0, 1.0, None, float("nan")]
    res = bootstrap(v, 42, 4000)
    assert res == {"n": 2, "mean": .5, "low": 0.0, "high": 1.0}


def test_package_version_bump_reuses_only_matching_frozen_run(tmp_path):
    import hashlib

    from energyintel.crosswell_cli import locate_run
    from energyintel.data import write_json

    lock = b'[[package]]\nname = "energyintel"\nversion = "0.2.0"\n'
    (tmp_path / "uv.lock").write_bytes(lock)
    new_hashes = {"protocol.toml": "example", "uv.lock": hashlib.sha256(lock).hexdigest()}
    old_lock = lock.replace(b"0.2.0", b"0.1.0")
    old_hashes = {**new_hashes, "uv.lock": hashlib.sha256(old_lock).hexdigest()}
    previous_name = hashlib.sha256(str(old_hashes).encode()).hexdigest()[:16]
    results = tmp_path / "results"
    previous = results / previous_name
    write_json(previous / "run.json", {"hashes": old_hashes})
    assert locate_run(tmp_path, results, "new", new_hashes) == previous
    assert locate_run(tmp_path, results, "new", {**new_hashes, "protocol.toml": "different"}) == results / "new"


def test_missingness_slice_with_only_unknown_labels_is_undefined():
    v = slice_metrics(np.array([-1, -1]), np.array([.2, .5]), .4)
    assert v["labeled_windows"] == 0 and v["unlabeled_windows"] == 2
    assert v["average_precision"] is None and v["recall"] is None


def test_replay_scores_ignore_labels_and_future_sensor_values():
    from sklearn.impute import SimpleImputer

    from energyintel.crosswell_replay import causal_scores
    from energyintel.experiments import RobustZ

    raw = pd.DataFrame({"timestamp": pd.date_range("2020-01-01", periods=330, freq="s"),
                        "P-A": np.arange(330, dtype=float), "class": 0})
    fit_frame = pd.DataFrame({"P-A__mean": [0., 1., 2.]})
    imputer = SimpleImputer().fit(fit_frame)
    frozen = {"columns": ["P-A__mean"], "imputer": imputer, "model": RobustZ().fit(fit_frame.to_numpy())}
    baseline = causal_scores(raw, frozen, {"step": 30})[1][0]
    raw.loc[300:, "P-A"] += 1000
    raw["class"] = 106
    assert causal_scores(raw, frozen, {"step": 30})[1][0] == baseline
