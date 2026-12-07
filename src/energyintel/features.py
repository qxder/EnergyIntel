"""Group splits and causal window features for timestamped 3W sensor data."""

import hashlib
import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import GroupShuffleSplit

from energyintel.data import COMMIT, checksum, invalid_sensor, read_config, write_json


METADATA = ["instance", "well", "source", "timestamp", "label"]
STATS = ("mean", "std", "min", "max", "last", "delta", "missing")


def settings(path):
    with path.open("rb") as stream:
        return tomllib.load(stream)


def group_split(real, cfg):
    wells = {row["well"]: row["well"] for row in real}

    def connected(well):
        while wells[well] != well:
            well = wells[well]
        return well

    series = {}
    for row in real:
        key, well = row["series_sha256"], row["well"]
        if key in series:
            wells[connected(well)] = connected(series[key])
        series[key] = well
    groups = np.array([connected(row["well"]) for row in real])
    events = np.array([row["event"] for row in real])
    multiple = {event for event in events if len(set(groups[events == event])) >= 3}
    positive = np.array([row["onset"] is not None for row in real])
    normal = np.array([row["phases"].get("normal", 0) > 0 for row in real])
    candidates = GroupShuffleSplit(n_splits=100, test_size=cfg["test_fraction"],
                                    random_state=cfg["seed"])
    best = None
    for index, (remaining, test) in enumerate(candidates.split(events, groups=groups)):
        inner = GroupShuffleSplit(n_splits=1, test_size=cfg["validation_fraction"] /
                                  (1 - cfg["test_fraction"]), random_state=cfg["seed"] + index)
        train_pos, val_pos = next(inner.split(remaining, groups=groups[remaining]))
        splits = {"train": remaining[train_pos], "validation": remaining[val_pos], "test": test}
        if not all(positive[ids].any() and normal[ids].any() for ids in splits.values()):
            continue
        coverage = sum(len(multiple.intersection(events[ids])) for ids in splits.values())
        size_penalty = sum(abs(len(ids) / len(real) - fraction) for ids, fraction in zip(
            splits.values(), (1 - cfg["test_fraction"] - cfg["validation_fraction"],
                              cfg["validation_fraction"], cfg["test_fraction"])
        ))
        score = (coverage, -size_penalty)
        if best is None or score > best[0]:
            best = score, splits
    if best is None:
        raise ValueError("Well split does not support both labels in all partitions")
    split = {name: [real[i] for i in indices] for name, indices in best[1].items()}
    assert_isolation(split)
    return split


def assert_isolation(split):
    for key in ("well", "path", "series_sha256"):
        sets = [{item[key] for item in group} for group in split.values()]
        if sum(map(len, sets)) != len(set.union(*sets)):
            raise ValueError(f"Overlapping train, validation, or test groups by {key}")


def select_sensors(train, definitions, cfg):
    rows = sum(row["rows"] for row in train)
    coverage = {sensor: sum(row["sensors"][sensor]["finite"] -
                            row["sensors"][sensor]["outside_declared_domain"] for row in train) /
                rows for sensor in definitions}
    ordering = sorted(coverage, key=lambda name: (-coverage[name], name))
    chosen = [name for name in ordering if coverage[name] >= cfg["min_train_sensor_coverage"]]
    return chosen[:cfg["max_sensors"]], coverage


def window_features(frame, sensors, phases, lengths, step, fill_limit, missing_limit):
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp", kind="stable")
    # Conflicting duplicate ticks have no canonical winner. Drop all copies;
    # the resulting gap forces a new segment.
    frame = frame.drop_duplicates("timestamp", keep=False).reset_index(drop=True)
    timestamps = frame["timestamp"]
    segments = timestamps.diff().ne(pd.Timedelta(seconds=1)).cumsum()
    labels = frame["class"].map({value: int(phase != "normal") for value, phase in phases.items()})
    labels = labels.fillna(-1).astype(np.int8)
    output = {length: [] for length in lengths}
    for _, block in frame.groupby(segments, sort=False):
        lengths_here = [length for length in lengths if len(block) >= length]
        if not lengths_here:
            continue
        values = block[sensors].astype("float64").replace([np.inf, -np.inf], np.nan)
        for name in sensors:
            values[name] = values[name].mask(invalid_sensor(name, values[name].to_numpy()))
        observed = values.notna().astype(np.float32)
        causal = values.ffill(limit=fill_limit) if fill_limit else values
        for length in lengths_here:
            ends = np.arange(length - 1, len(block), step)
            rolling = causal.rolling(length, min_periods=1)
            missing = 1 - observed.rolling(length).mean().iloc[ends]
            means = rolling.mean().iloc[ends].mask(missing > missing_limit)
            stdev = rolling.std(ddof=0).iloc[ends].mask(missing > missing_limit)
            minimum = rolling.min().iloc[ends].mask(missing > missing_limit)
            maximum = rolling.max().iloc[ends].mask(missing > missing_limit)
            last = causal.iloc[ends].mask(missing > missing_limit)
            change = (causal - causal.shift(length - 1)).iloc[ends].mask(missing > missing_limit)
            features = pd.concat([table.add_suffix(f"__{name}") for name, table in zip(
                STATS, (means, stdev, minimum, maximum, last, change, missing)
            )], axis=1).astype(np.float32)
            features["timestamp"] = block["timestamp"].iloc[ends]
            features["label"] = labels.loc[features.index]
            output[length].append(features)
    return {length: pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
            for length, parts in output.items()}


def prepare(root, audit_path, config_path, output):
    cfg = settings(config_path)
    audit_bytes = audit_path.read_bytes()
    audit = json.loads(audit_bytes)
    if not audit["complete"] or audit["upstream_commit"] != COMMIT:
        raise ValueError("Prepare requires a complete audit for the pinned official tree")
    if cfg["step_seconds"] <= 0 or any(length < 2 for length in cfg["window_lengths"]):
        raise ValueError("Window lengths must be at least 2 seconds, with a positive step")
    _, phases, definitions = read_config(root)
    real = [row for row in audit["instances"] if row["source"] == "real"]
    split = group_split(real, cfg)
    sensors, coverage = select_sensors(split["train"], definitions, cfg)
    if not sensors:
        raise ValueError("No sensors meet training coverage")
    signature = hashlib.sha256(audit_bytes + config_path.read_bytes() +
                               Path(__file__).read_bytes()).hexdigest()
    run = output / signature[:16]
    expected = [(part, length) for part in split for length in cfg["window_lengths"]]
    files = {key: run / f"{key[0]}-{key[1]}.parquet" for key in expected}
    if (run / "split.json").exists() and all(path.exists() for path in files.values()):
        return run
    run.mkdir(parents=True, exist_ok=True)
    import pyarrow as pa
    counts = {}
    for part, instances in split.items():
        writers = {}
        try:
            for i, instance in enumerate(instances, 1):
                file = root / instance["path"]
                if checksum(file.read_bytes())[1] != instance["sha256"]:
                    raise ValueError(f"File changed since audit: {file}")
                table = pq.read_table(file, columns=["timestamp", "class", *sensors])
                frame = table.to_pandas(ignore_metadata=True)
                results = window_features(frame, sensors, phases, cfg["window_lengths"],
                                          cfg["step_seconds"], cfg["forward_fill_seconds"],
                                          cfg["max_window_missing"])
                for length, features in results.items():
                    if features.empty:
                        continue
                    features.insert(0, "instance", instance["path"])
                    features.insert(1, "well", instance["well"])
                    features.insert(2, "source", "real")
                    table = pa.Table.from_pandas(features, preserve_index=False)
                    if length not in writers:
                        key = part, length
                        writers[length] = pq.ParquetWriter(files[key].with_suffix(".tmp"), table.schema,
                                                           compression="zstd")
                        counts[f"{part}-{length}"] = 0
                    writers[length].write_table(table)
                    counts[f"{part}-{length}"] += len(features)
                if i % 100 == 0:
                    print(f"Prepared {part}: {i}/{len(instances)} instances", flush=True)
        finally:
            for writer in writers.values():
                writer.close()
        for length in writers:
            path = files[part, length]
            path.with_suffix(".tmp").replace(path)
    if not all(path.exists() for path in files.values()):
        raise ValueError("A configured split-window configuration produced no valid windows")
    write_json(run / "split.json", {
        "signature": signature, "version": audit["version"], "upstream_commit": COMMIT,
        "config": cfg, "audit_sha256": hashlib.sha256(audit_bytes).hexdigest(),
        "selected_sensors": sensors, "train_sensor_coverage": coverage,
        "feature_columns": [f"{name}__{stat}" for stat in STATS for name in sensors],
        "window_counts": counts, "well_isolation": "passed", "exact_series_isolation": "passed",
        "split": {part: [{key: row[key] for key in (
            "path", "well", "source", "event", "sha256", "series_sha256", "phases", "onset",
            "last_positive", "steady_onset"
        )} for row in group] for part, group in split.items()},
    })
    return run
