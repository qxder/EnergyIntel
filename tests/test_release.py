"""Offline release checks using short, hand-calculable synthetic fixtures."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energyintel.cli import main
from energyintel.crosswell import Scored, configuration_complete, final_metrics, summary
from energyintel.crosswell_alarm import alarm_state, episodes
from energyintel.data import COMMIT, VERSION, write_json
from energyintel.evaluation import binary_metrics
from energyintel.experiments import prepared_for, relative_reference


def test_empty_window_metrics_with_unknown_or_missing_labels():
    values = binary_metrics(np.array([-1]), np.array([.8]), .5)
    assert values["unlabeled_windows"] == 1 and values["labeled_windows"] == 0
    assert values["average_precision"] is None and values["f1"] is None
    assert binary_metrics(np.array([], dtype=int), np.array([]), .5)["accuracy"] is None


@pytest.mark.parametrize("scores, labels, strict, overlap, new, occupation", [
    ([1, 1, 1, 1, 1], [0, 0, 1, 1, 1], 0, 1, 1, 1.0),
    ([0, 0, 0, 0, 0], [0, 0, 1, 1, 1], 0, 0, 0, 0.0),
    ([0, 0, 1, 1, 1], [0, 0, 1, 1, 1], 1, 1, 0, 0.0),
    ([0, 0, 1, 0, 1], [0, 0, 1, 1, 1], 2, 0, 0, 0.0),
    ([1, 1, 1, 1, 1], [-1, 0, 1, 1, 1], 0, 1, 0, 1.0),
])
def test_alarm_protocol_full_metric_trace(scores, labels, strict, overlap, new, occupation):
    stamps = pd.date_range("2020", periods=5, freq="30s")
    start = stamps[0].value // 10**9
    observed_labels = [[start + 30*i, start + 30*(i+1), lab] for i, lab in enumerate(labels[:2])]
    observed_labels += [[start + 60, start + 150, 1]]
    item = {"path": "i", "well": "A", "event": 2, "rows": 150,
            "onset": "2020-01-01T00:01:00", "phases": {
                "normal": 30 * labels.count(0), "unlabeled": 30 * labels.count(-1)}}
    frame = pd.DataFrame({"instance": "i", "well": "A", "timestamp": stamps, "label": labels, "score": scores})
    cfg = {"step": 30, "overlap_seconds": 60, "merge_gap_seconds": 60}
    policy = {"threshold": .5, "k": 1, "low": None, "recovery": 1}
    trace, cases, _ = final_metrics(Scored(frame, [item], cfg), policy, {"i": observed_labels}, cfg)
    totals = summary(trace, cases, .5)
    assert totals["strict"] == min(strict, 1)
    assert totals["overlap"] == overlap
    assert totals["normal_triggers"] == new
    assert totals["occupancy"] == occupation
    assert totals["unknown_alarm_seconds"] == 30 * labels.count(-1)


def test_alarm_confirmation_resets_at_gaps_and_merging_keeps_duration():
    times = np.array([0, 30, 90, 120, 150, 180, 210])
    reset = np.r_[True, np.diff(times) != 30]
    active, trig = alarm_state(np.array([0, 1, 1, 1, 0, 1, 1]), reset, .5, 2)
    assert np.flatnonzero(trig).tolist() == [3, 6]
    durations, merged = episodes(times, active, reset, 30, 60)
    assert merged == 1
    assert durations.tolist() == [30, 30]


def test_no_scoring_window_and_wells_without_events():
    rows = [{"path": "e", "well": "A", "event": 1, "rows": 30, "onset": "2020-01-01",
             "phases": {}},
            {"path": "n", "well": "B", "event": 0, "rows": 30, "onset": None,
             "phases": {"normal": 30}}]
    frame = pd.DataFrame({"instance": ["n"], "well": ["B"], "timestamp": pd.to_datetime(["2020-01-01"]),
                          "label": [0], "score": [1.]})
    cfg = {"step": 30, "overlap_seconds": 60, "merge_gap_seconds": 60}
    t = int(pd.Timestamp("2020-01-01").value // 10**9)
    pred, cases, evaluated = final_metrics(Scored(frame, rows, cfg),
        {"threshold": .5, "k": 1, "low": None, "recovery": 1},
        {"e": [[t, t+30, 1]], "n": [[t, t+30, 0]]}, cfg)
    m = summary(pred, cases, .5)
    assert m["scorable_events"] == 0 and m["events"] == 1 and m["missed"] == 1
    assert m["normal_triggers"] == 1 and evaluated["macro"] == 0
    assert summary(pred, [c for c in cases if c["well"] == "B"], .5)["strict_rate"] is None


def test_moved_run_uses_relative_cache_metadata(tmp_path):
    p = tmp_path / "archive/data/features"
    p.mkdir(parents=True)
    run = tmp_path / "archive/results/experiments/id"
    run.mkdir(parents=True)
    record = {"prepared": relative_reference(p, run)}
    moved = tmp_path / "moved"
    (tmp_path / "archive").rename(moved)
    assert prepared_for(moved / "results/experiments/id", record) == moved / "data/features"


def test_incomplete_experiment_cannot_be_reused(tmp_path):
    write_json(tmp_path / "metrics.json", {"strategies": {"T0": {}}})
    assert not configuration_complete(tmp_path)
    for name in ("model.joblib", "calibration.json", "T0-predictions.parquet", "T0-events.json"):
        (tmp_path / name).touch()
    assert configuration_complete(tmp_path)


def test_clean_cli_and_dataset_notice(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["crosswell", "--help"])
    assert exc.value.code == 0
    assert "--prepared" in capsys.readouterr().out
    note = (Path(__file__).parents[1] / "NOTICE").read_text(encoding="utf-8")
    assert COMMIT in note and VERSION in note and "CC BY 4.0" in note


def test_offline_cli_fit_and_evaluate_with_distinct_wells(tmp_path):
    prepared, results = tmp_path / "prepared", tmp_path / "results"
    prepared.mkdir()
    split = {}
    for part, well in (("train", "A"), ("validation", "B"), ("test", "C")):
        stamp = pd.date_range("2020", freq="30s", periods=6)
        name = f"{well}.parquet"
        split[part] = [{"path": name, "well": well, "series_sha256": well, "event": 4,
                        "phases": {"normal": 90}, "onset": str(stamp[3]), "steady_onset": str(stamp[3])}]
        pd.DataFrame({"instance": name, "well": well, "source": "real", "timestamp": stamp,
                      "label": [0, 0, 0, 1, 1, 1], "P-A__mean": [1., 2., 1., 9., 10., 11.],
                      "P-A__missing": 0.0}).to_parquet(prepared / f"{part}-300.parquet")
    write_json(prepared / "split.json", {"signature": "synthetic", "version": VERSION,
        "upstream_commit": COMMIT, "audit_sha256": "synthetic", "split": split,
        "feature_columns": ["P-A__mean", "P-A__missing"],
        "config": {"window_lengths": [300], "models": ["robust_z"], "max_fit_windows": 100,
                   "seed": 42, "step_seconds": 30, "alarm_persistence": [1]}})
    main(["train", "--prepared", str(prepared), "--results", str(results)])
    run, = (results / "experiments").iterdir()
    main(["evaluate", "--run", str(run), "--results", str(results)])
    output = results / "predictions" / run.name / "300-robust_z.parquet"
    trace = pd.read_parquet(output)
    assert set(trace["well"]) == {"C"}
    assert trace["trigger"].tolist() == [False, False, False, True, False, False]
    old_bytes = output.read_bytes()
    main(["evaluate", "--run", str(run), "--results", str(results)])
    assert output.read_bytes() == old_bytes
