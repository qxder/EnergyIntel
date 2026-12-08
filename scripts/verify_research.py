"""Recompute archived results from local raw files and prediction traces."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score

from energyintel.crosswell_alarm import BASELINE, PREPARED, freeze
from energyintel.crosswell_data import verify_folds
from energyintel.data import COMMIT, VERSION, checksum, git_tree, identity, read_config, write_json
from energyintel.features import assert_isolation


def read(path):
    return json.loads(path.read_bytes())


def same(actual, recorded):
    if recorded is None or actual is None:
        assert recorded is actual
    else:
        np.testing.assert_allclose(actual, recorded, rtol=1e-12, atol=1e-12)


def inspect_data(root, report):
    manifest = read(root / "manifest.json")
    assert (manifest["upstream_commit"], manifest["version"], manifest["data_license"]) == (
        COMMIT, VERSION, "CC-BY-4.0")
    expected = git_tree(root)
    rows = {i["path"]: i for i in report["instances"]}
    paths = {i["path"] for i in manifest["files"]}
    assert paths == set(expected) and set(rows) == {p for p in expected if p.endswith(".parquet")}
    files, sizes, samples, wells = Counter(), Counter(), Counter(), set()
    for entry in manifest["files"]:
        path = entry["path"]
        f = root / path
        data = f.read_bytes()
        assert len(data) == entry["bytes"]
        assert checksum(data) == (expected[path], entry["sha256"])
        if path in rows:
            r = rows[path]
            event, source, well = identity(path)
            n = pq.ParquetFile(f).metadata.num_rows
            assert (event, source, well, n, entry["sha256"]) == (
                r["event"], r["source"], r["well"], r["rows"], r["sha256"])
            files[source] += 1
            sizes[source] += len(data)
            samples[source] += n
            if well:
                wells.add(well)
    return {"files": dict(files), "samples": dict(samples), "bytes": dict(sizes),
            "parquet_files": files.total(), "observations": samples.total(), "real_wells": len(wells),
            "metadata_files": len(paths) - len(rows), "real_phases": report["by_source"]["real"]["phases"]}


def classify(labels, scores, threshold):
    pred = scores >= threshold
    tp = int((pred & (labels == 1)).sum())
    fp = int((pred & (labels == 0)).sum())
    fn = int((~pred & (labels == 1)).sum())
    tn = int((~pred & (labels == 0)).sum())
    known = labels >= 0
    ap = float(average_precision_score(labels[known], scores[known])) if tp + fn and tn + fp else None
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "average_precision": ap,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def sequential(times, scores, step, policy):
    """Independent alarm decoder with explicit state and consecutive counts."""
    status = np.zeros(len(times), dtype=bool)
    edges = np.zeros(len(times), dtype=bool)
    high = low = 0
    previous = None
    alarm = False
    for k, (time, score) in enumerate(zip(times.tolist(), scores.tolist())):
        if previous is None or time - previous != step or not np.isfinite(score):
            high = low = 0
            alarm = False
        before = alarm
        if score >= policy["threshold"]:
            high += 1
        else:
            high = 0
        release = policy.get("low")
        if release is None:
            alarm = high >= policy["k"]
        else:
            low = low + 1 if score < release else 0
            if alarm and low >= policy["recovery"]:
                alarm = False
            if high >= policy["k"]:
                alarm = True
        status[k], edges[k], previous = alarm, alarm and not before, time
    return status, edges


def raw_label_time(root, instance, phase_map):
    raw = pq.read_table(root / instance, columns=["timestamp", "class"]).to_pandas(ignore_metadata=True)
    time = raw["timestamp"].to_numpy(dtype="datetime64[s]").astype("int64")
    label = raw["class"].map(phase_map).fillna(-1).to_numpy(dtype="int8")
    return time, label


def physical(file_time, file_label, t, active, step, minimum):
    if not len(t):
        return (0, 0, False)
    ix = np.searchsorted(t, file_time, side="right") - 1
    valid = ix >= 0
    latest = np.maximum(ix, 0)
    alarm = valid & (file_time < t[latest] + step) & active[latest]
    overlap = alarm & (file_label == 1)
    run_starts = np.flatnonzero(overlap & np.r_[True, (~overlap[:-1]) | (np.diff(file_time) != 1)])
    run_ends = np.flatnonzero(overlap & np.r_[(~overlap[1:]) | (np.diff(file_time) != 1), True])
    hit = bool(np.any(file_time[run_ends] - file_time[run_starts] + 1 >= minimum))
    return int((alarm & (file_label == 0)).sum()), int((alarm & (file_label == -1)).sum()), hit


def trace_result(frame, rows, policy, raw_times=None, events=None, minimum=60):
    groups = {s: g.sort_values("timestamp") for s, g in frame.groupby("instance")}
    assert not set(groups) - {r["path"] for r in rows}
    well = defaultdict(lambda: [0, 0])
    counts, causes = Counter(), Counter()
    delays = []
    for row in rows:
        path = row["path"]
        well_count = well[row["well"]]
        trace = groups.get(path, frame.iloc[:0])
        labels, scores = trace["label"].to_numpy(), trace["score"].to_numpy()
        times = trace["timestamp"].to_numpy(dtype="datetime64[s]").astype("int64")
        assert np.isfinite(scores).all() and np.all(np.diff(times) > 0)
        active, triggers = sequential(times, scores, 30, policy)
        np.testing.assert_array_equal(active, trace["alarm"])
        np.testing.assert_array_equal(triggers, trace["trigger"])
        is_event = row["onset"] is not None
        counts["normal_seconds"] += row["phases"].get("normal", 0)
        counts["normal_windows"] += int((labels == 0).sum())
        counts["normal_active"] += int(((labels == 0) & active).sum())
        counts["normal_new"] += int(((labels == 0) & triggers).sum())
        counts["events"] += is_event
        well_count[1] += is_event
        if raw_times is not None:
            raw_time, raw_label = raw_times[path]
            normal_s, unknown_s, hit = physical(raw_time, raw_label, times, active, 30, minimum)
            counts["normal_alarm_s"] += normal_s
            counts["unknown_alarm_s"] += unknown_s
            counts["overlap"] += is_event and hit
            if events is not None and "normal_alarm_seconds" in events[path]:
                ref = events[path]
                assert (normal_s, unknown_s, is_event and hit) == (
                    ref["normal_alarm_seconds"], ref["unknown_alarm_seconds"], ref["overlap"])
        if not is_event:
            continue
        onset = np.datetime64(row["onset"], "s").astype("int64")
        hit_time = times[triggers & (labels == 1) & (times >= onset)]
        hit = bool(hit_time.size)
        delay = int(hit_time[0] - onset) if hit else None
        if events is not None:
            ref = events[path]
            assert (hit, delay) == (ref.get("strict", ref.get("detected")),
                                   ref.get("strict_delay", ref.get("delay_seconds")))
        if hit:
            delays.append(delay)
            counts["strict"] += 1
            well_count[0] += 1
        elif raw_times is not None:
            positive = labels == 1
            if not positive.any():
                cause = "D"
            elif not (scores[positive] >= policy["threshold"]).any():
                cause = "A"
            elif not active[positive].any():
                cause = "B"
            else:
                i = np.searchsorted(times, onset, side="right") - 1
                carry = (i >= 0 and active[i] and onset < times[i] + 30 and
                         np.any(triggers & (times < onset)))
                cause = "C" if carry else "G"
            causes[cause] += 1
    return counts, dict(well), delays, causes


def baseline(project, raw, mapping):
    results = project / "results"
    split = read(project / "data/processed" / PREPARED / "split.json")["split"]
    assert_isolation(split)
    test = split["test"]
    assert all(r["source"] == "real" for part in split.values() for r in part)
    main = None
    for p in sorted((results / "predictions" / BASELINE).glob("*.parquet")):
        metrics_dir = results / "metrics" / BASELINE
        info = read(metrics_dir / (p.stem + ".json"))
        predictions = pd.read_parquet(p)
        policy = {"threshold": info["threshold"], "k": info["persistence_windows"]}
        expected = {p["instance"]: p for p in read(metrics_dir / "events" / (p.stem + ".json"))}
        is_main = p.stem == "300-robust_z"
        raw_labels = {i["path"]: raw_label_time(raw, i["path"], mapping) for i in test} if is_main else None
        c, well, delays, cause = trace_result(predictions, test, policy, raw_labels, expected)
        calc = classify(predictions["label"].to_numpy(), predictions["score"].to_numpy(), info["threshold"])
        for key, value in calc.items():
            same(value, info["test_windows"][key])
        actual = info["test_events"]
        same(c["strict"], actual["detected_events"])
        same(c["normal_new"], actual["normal_false_alarms"])
        median = float(np.median(delays)) if delays else None
        same(median, actual["median_delay_s"])
        if is_main:
            main = {**dict(c), **calc, "median_delay_s": median, "misses": dict(cause),
                    "well_hits_events": well, "macro": float(np.mean([a/b for a,b in well.values() if b]))}
    assert main is not None and len(list((results / "predictions" / BASELINE).glob("*.parquet"))) == 18
    return {"configurations": 18, **main}


def crosswell(project, raw, rows, mapping):
    experiment = project / "experiments/v0.2.0"
    plan = read(experiment / "folds.json")
    validate = {f["id"]: f for f in plan["folds"]}
    verify_folds(rows, plan)
    run = project / "results/v0.2.0/3a141b78a8ca8cc3"
    protocol = read(run / "run.json")
    assert protocol["protocol"]["primary_new_alarm_cap"] == .3
    assert protocol["protocol"]["primary_occupancy_cap"] == .10
    provenance = {"folds.json": experiment / "folds.json", "protocol.toml": experiment / "protocol.toml"}
    for key, path in provenance.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == protocol["hashes"][key]
    overview = defaultdict(lambda: {"counts": Counter(), "wells": {}, "labels": [], "scores": [],
                                    "budgets": 0, "delays": [], "folds": []})
    focus = ("robust_z", "M0", 300)
    stored = sorted(run.glob("fold*/metrics.json"))
    evaluations = 0
    for path in stored:
        found = read(path)
        fold = validate[found["fold"]]
        cal = read(path.parent / "calibration.json")
        assert set(cal["outer_train_wells"]) == set(fold["train"]) and len(cal["inner"]) == 3
        assert set(found["test_wells"]) == set(fold["test"])
        test = [r for r in rows if r["well"] in fold["test"]]
        recipe = (found["model"], found["mode"], found["window"])
        for name, stored_metrics in found["strategies"].items():
            evaluations += 1
            policy = cal["policies"][name]
            assert policy == stored_metrics["policy"]
            if name in {"T1", "T3"}:
                assert policy["threshold"] in protocol["protocol"]["threshold_percentiles"]
                assert policy["k"] in protocol["protocol"]["alarm_counts"]
                assert cal["grids"][name]["candidates"]
            pred = pd.read_parquet(path.parent / f"{name}-predictions.parquet")
            assert set(pred["well"]) == set(fold["test"])
            assert pred["source"].eq("real").all()
            expected = {p["instance"]: p for p in read(path.parent / f"{name}-events.json")}
            key = (*recipe, name)
            # Decode the raw one-second labels independently for the focal strategies.
            raw_labels = {i["path"]: raw_label_time(raw, i["path"], mapping) for i in test} if recipe == focus else None
            c, w, delays, _ = trace_result(pred, test, policy, raw_labels, expected)
            assert not set(w) & overview[key]["wells"].keys()
            overall = stored_metrics["overall"]
            for got, want in ((c["strict"], "strict"), (c["events"], "events"), (c["normal_new"], "normal_triggers"),
                              (c["normal_seconds"], "normal_seconds"), (c["normal_windows"], "negative_windows")):
                same(got, overall[want])
            cap = protocol["protocol"]["primary_new_alarm_cap"]
            occ_cap = protocol["protocol"]["primary_occupancy_cap"]
            fah = c["normal_new"] * 3600 / c["normal_seconds"]
            occupancy = c["normal_active"] / c["normal_windows"]
            same(fah, overall["false_per_hour"])
            same(occupancy, overall["occupancy"])
            bucket = overview[key]
            bucket["counts"].update(c)
            bucket["wells"].update(w)
            bucket["labels"].append(pred["label"].to_numpy())
            bucket["scores"].append(pred["score"].to_numpy())
            bucket["budgets"] += fah <= cap and occupancy <= occ_cap
            bucket["delays"].extend(delays)
            bucket["folds"].append({"id": found["fold"], "events": c["events"], "strict": c["strict"],
                                    "normal_occupancy": occupancy, "normal_new_per_hour": fah})
    summary = pd.read_csv(project / "reports/v0.2.0/summary.csv").set_index(["model", "mode", "window", "strategy"])
    selected = {}
    for key, b in overview.items():
        assert len(b["wells"]) == 40
        c, w = b["counts"], b["wells"]
        labels, scores = np.concatenate(b["labels"]), np.concatenate(b["scores"])
        pooled = classify(labels, scores, 0)["average_precision"]
        macro = float(np.mean([a/n for a,n in w.values() if n]))
        occupancy = c["normal_active"] / c["normal_windows"]
        fah = c["normal_new"] * 3600 / c["normal_seconds"]
        s = summary.loc[key]
        for got, name in ((pooled, "average_precision"), (macro, "macro"), (occupancy, "occupancy"),
                          (fah, "false_per_hour"), (c["strict"], "strict"), (c["events"], "events"),
                          (b["budgets"], "folds_meet_primary_burden")):
            same(got, s[name])
        if key[:3] == focus or key == ("random_forest", "M2", 300, "T0"):
            selected["/".join(map(str, key))] = {
                **dict(c), "macro": macro, "average_precision": pooled, "normal_occupancy": occupancy,
                "normal_new_per_hour": fah, "budget_folds": int(b["budgets"]),
                "median_delay_s": float(np.median(b["delays"])) if b["delays"] else None,
                "event_wells": sum(n > 0 for a,n in w.values()), "well_hits_events": w,
                "folds": b["folds"]}
    assert len(stored) == 48 and evaluations == 96 and len(overview) == 24
    return {"configurations": len(stored), "evaluations": evaluations, "wells": 40, "selected": selected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/rc-audit.json"))
    args = parser.parse_args()
    project = Path.cwd()
    raw = project / "data/raw/3w"
    report = read(project / "reports/data-audit.json")
    freeze(project, project / "experiments/v0.2.0")
    print("Historical baseline hashes verified", flush=True)
    data = inspect_data(raw, report)
    print("Pinned source and all local file hashes verified", flush=True)
    _, phases, _ = read_config(raw)
    mapping = {k: 0 if p == "normal" else 1 for k, p in phases.items()}
    real = [r for r in report["instances"] if r["source"] == "real"]
    b = baseline(project, raw, mapping)
    print("All historical configurations and original alarm traces verified", flush=True)
    cw = crosswell(project, raw, real, mapping)
    write_json(args.output, {"upstream_commit": COMMIT, "data": data, "baseline": b, "crosswell": cw})
    print(f"Independent verification complete: {args.output}")


if __name__ == "__main__":
    main()
