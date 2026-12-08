"""Nested group manifests, overlap checks and reusable label-independent window features."""

import hashlib
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import GroupKFold

from energyintel.crosswell_alarm import PREPARED, digest, read_json, seconds
from energyintel.data import COMMIT, invalid_sensor, read_config, write_json
from energyintel.features import METADATA, STATS, assert_isolation, window_features


def group_components(rows):
    parent = {row["well"]: row["well"] for row in rows}
    hashes = {}

    def representative(well):
        while parent[well] != well:
            well = parent[well]
        return well

    for row in rows:
        well, fingerprint = row["well"], row["series_sha256"]
        if fingerprint in hashes:
            parent[representative(well)] = representative(hashes[fingerprint])
        hashes[fingerprint] = well
    return [representative(row["well"]) for row in rows]


def make_groups(rows, count, seed):
    groups = np.array(group_components(rows))
    events = np.array([row["event"] for row in rows])
    wells = np.array([row["well"] for row in rows])
    positives = np.array([row["onset"] is not None for row in rows])
    normals = np.array([row["phases"].get("normal", 0) > 0 for row in rows])
    target = {e: min(count, len(np.unique(groups[events == e]))) for e in np.unique(events)}
    best, selected = None, None
    for trial in range(100):
        splitter = GroupKFold(n_splits=count, shuffle=True, random_state=seed + trial)
        partitions = [test for _, test in splitter.split(events, groups=groups)]
        if any(not positives[p].any() or not normals[p].any() for p in partitions):
            continue
        coverage = sum(sum(e in events[p] for p in partitions) / target[e] for e in target)
        sizes = [len(np.unique(wells[p])) for p in partitions]
        key = (max(sizes) - min(sizes), -coverage, np.std([positives[p].sum() for p in partitions]))
        if best is None or key < best:
            best, selected = key, partitions
    if selected is None:
        raise ValueError("No grouped split with normal and positive labels in every partition")
    return [sorted(set(wells[p])) for p in selected]


def partition(rows, wells):
    return [row for row in rows if row["well"] in wells]


def verify_folds(rows, plan):
    all_wells = {row["well"] for row in rows}
    seen = []
    for fold in plan["folds"]:
        train, test = set(fold["train"]), set(fold["test"])
        if train & test or train | test != all_wells:
            raise ValueError("Outer group isolation failure")
        assert_isolation({"train": partition(rows, train), "test": partition(rows, test)})
        inner = []
        for sub in fold["inner"]:
            fit, val = set(sub["train"]), set(sub["validation"])
            if fit & val or fit | val != train:
                raise ValueError("Inner/outer group isolation failure")
            assert_isolation({"train": partition(rows, fit), "validation": partition(rows, val)})
            inner.extend(val)
        if Counter(inner) != Counter(train):
            raise ValueError("Inner validation must cover each training well once")
        seen.extend(test)
    if Counter(seen) != Counter(all_wells):
        raise ValueError("Every real well must serve as outer test exactly once")


def plan_folds(rows, cfg, audit_file, target):
    sha = digest(audit_file)
    if target.exists():
        plan = read_json(target)
        if plan["audit_sha256"] != sha or plan["seed"] != cfg["seed"]:
            raise ValueError("Existing plan belongs to a different input or seed")
        verify_folds(rows, plan)
        return plan
    folds = []
    wells = {row["well"] for row in rows}
    for count, test in enumerate(make_groups(rows, cfg["outer_folds"], cfg["seed"]), 1):
        train = sorted(wells - set(test))
        training = partition(rows, train)
        validation = make_groups(training, cfg["inner_folds"], cfg["seed"] + count * 100)
        fmt = lambda selection: dict(sorted(Counter(r["event"] for r in partition(rows, selection)).items()))
        folds.append({"id": count, "test": test, "train": train, "test_events_by_file": fmt(test),
                      "train_events_by_file": fmt(train),
                      "inner": [{"train": sorted(set(train) - set(val)), "validation": val,
                                 "validation_events_by_file": fmt(val)} for val in validation]})
    plan = {"upstream_commit": COMMIT, "audit_sha256": sha, "seed": cfg["seed"],
            "grouping": "well and exact input series", "folds": folds}
    verify_folds(rows, plan)
    write_json(target, plan)
    return plan


def raw_frame(raw, item, columns):
    return pq.read_table(raw / item["path"], columns=columns).to_pandas(ignore_metadata=True)


def cache_windows(project, raw, audit_file, rows, cfg, results, prepared=None):
    old = prepared or project / "data/processed" / PREPARED
    _, phases, sensors = read_config(raw)
    config = read_json(old / "split.json")
    if cfg["step"] != config["config"]["step_seconds"]:
        raise ValueError("Window grid differs from the historical cache")
    if config["audit_sha256"] != digest(audit_file):
        raise ValueError("Prepared windows and audit come from different snapshots")
    algorithm = Path(__file__).with_name("features.py")
    proof = {"audit_sha256": digest(audit_file), "feature_code_sha256": digest(algorithm),
             "recipe_sha256": digest(Path(__file__)), "feature_config": header_config(config),
             "baseline_split_sha256": digest(old / "split.json"), "sensors": list(sensors),
             "data_code_sha256": digest(Path(__file__).with_name("data.py")), "source": COMMIT,
             "source_windows": {f"{part}-{length}.parquet": digest(old / f"{part}-{length}.parquet")
                                for part in config["split"] for length in cfg["windows"]}}
    run = results / ("features-" + hashlib.sha256(str(proof).encode()).hexdigest()[:12])
    marker = run / "complete.json"
    if marker.is_file():
        recorded = read_json(marker)
        if (all(recorded.get(k) == v for k, v in proof.items()) and
                all((run / name).is_file() and digest(run / name) == sha
                    for name, sha in recorded["outputs"].items())):
            return run
        raise ValueError(f"Window cache no longer matches its receipt: {run}")
    run.mkdir(parents=True, exist_ok=True)
    base_sensors = config["selected_sensors"]
    extra = [name for name in sensors if name not in base_sensors]
    phase_runs = {}
    samples = []
    refs = ["P-TPT", "T-TPT", "P-PDG", "T-PDG", "P-ANULAR"]
    begin = perf_counter()
    for part, files in config["split"].items():
        lengths = cfg["windows"]
        old_frames = {length: dict(tuple(pd.read_parquet(old / f"{part}-{length}.parquet")
                                         .groupby("instance", sort=False))) for length in lengths}
        writers = {}
        try:
            for idx, item in enumerate(files, 1):
                frame = raw_frame(raw, item, ["timestamp", "class", "state",
                                              *dict.fromkeys([*extra, *refs])])
                mapping = {key: 0 if phase == "normal" else 1 for key, phase in phases.items()}
                label = frame["class"].map(mapping).fillna(-1).to_numpy(dtype=np.int8)
                times = seconds(frame["timestamp"])
                start = np.r_[0, np.flatnonzero((label[1:] != label[:-1]) | (np.diff(times) != 1)) + 1]
                end = np.r_[start[1:] - 1, len(times) - 1]
                phase_runs[item["path"]] = np.stack([times[start], times[end] + 1, label[start]], axis=1).tolist()
                sample = frame.iloc[::60][["timestamp", "class", "state", *refs]].copy()
                for sensor in refs:
                    sample[sensor] = sample[sensor].mask(invalid_sensor(sensor, sample[sensor].to_numpy()))
                samples.append(sample.assign(well=item["well"], instance=item["path"],
                                             phase=sample["class"].map(phases).fillna("unlabeled")))
                extended = window_features(frame, extra, phases, lengths, cfg["step"],
                                           config["config"]["forward_fill_seconds"],
                                           config["config"]["max_window_missing"])
                for length in lengths:
                    key = item["path"]
                    old_part = old_frames[length].get(key)
                    new = extended[length]
                    if old_part is None and new.empty:
                        continue
                    if old_part is None or new.empty:
                        raise ValueError(f"Cache coverage differs for {key}")
                    old_part = old_part.reset_index(drop=True)
                    for column in ("timestamp", "label"):
                        if not np.array_equal(old_part[column], new[column]):
                            raise ValueError(f"Cache alignment differs for {key}: {column}")
                    combined = pd.concat([old_part, new.drop(columns=["timestamp", "label"])], axis=1)
                    table = pa.Table.from_pandas(combined, preserve_index=False)
                    if length not in writers:
                        writers[length] = pq.ParquetWriter(run / f"{part}-{length}.tmp", table.schema,
                                                           compression="zstd")
                    writers[length].write_table(table)
                if idx % 200 == 0:
                    print(f"Extended {part} cache: {idx}/{len(files)}", flush=True)
        finally:
            for writer in writers.values():
                writer.close()
        for length in writers:
            (run / f"{part}-{length}.tmp").replace(run / f"{part}-{length}.parquet")
    if set(phase_runs) != {row["path"] for row in rows}:
        raise ValueError("Phase cache does not cover the real inventory")
    write_json(run / "phase-runs.json", phase_runs)
    pd.concat(samples, ignore_index=True).to_parquet(run / "sensor-samples.parquet", index=False)
    products = [*proof["source_windows"], "phase-runs.json", "sensor-samples.parquet"]
    write_json(marker, {**proof, "feature_seconds": perf_counter() - begin,
                        "outputs": {name: digest(run / name) for name in products}})
    return run


def header_config(config):
    return {key: config["config"][key] for key in (
        "step_seconds", "forward_fill_seconds", "max_window_missing")}


def overlap_pair(a, b, sensors):
    left = a.set_index("timestamp")
    right = b.set_index("timestamp")
    times = left.index.intersection(right.index)
    left, right = left.loc[times], right.loc[times]
    x, y = left[sensors].to_numpy(), right[sensors].to_numpy()
    observed = np.isfinite(x) & np.isfinite(y)
    mismatch = observed & (x != y)
    identical = (np.any(observed, axis=1) & np.all((x == y) |
                 (np.isnan(x) & np.isnan(y)), axis=1))
    labels = left["class"].notna() & right["class"].notna()
    conflict = labels & left["class"].ne(right["class"])
    return {"overlap_seconds": len(times), "both_sensor_cells": int(observed.sum()),
            "unequal_sensor_cells": int(mismatch.sum()), "exact_sensor_seconds": int(identical.sum()),
            "joint_labeled_seconds": int(labels.sum()), "conflicting_label_seconds": int(conflict.sum()),
            "confirmed_repeat_seconds": int((identical & labels & ~conflict).sum())}


def overlap_analysis(raw, audit, reports):
    from functools import lru_cache

    _, _, sensors = read_config(raw)
    instances = {item["path"]: item for item in audit["instances"]}
    reports.mkdir(parents=True, exist_ok=True)

    @lru_cache(maxsize=8)
    def load(name):
        return raw_frame(raw, instances[name], ["timestamp", "class", *sensors])

    records = []
    for a, b in audit["same_well_overlaps"]:
        left, right = instances[a], instances[b]
        shared = (left["onset"] and right["onset"] and
                  max(left["onset"], right["onset"]) <= min(left["last_positive"], right["last_positive"]))
        records.append({"well": left["well"], "left": a, "right": b,
                        "positive_span_overlap": bool(shared),
                        "event_directory_agrees": left["event"] == right["event"],
                        **overlap_pair(load(a), load(b), list(sensors))})
    pairs = pd.DataFrame(records)
    pairs.to_csv(reports / "overlap-pairs.csv", index=False)
    return pairs
