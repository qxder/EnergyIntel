"""Nested real-well model fitting and frozen alarm-policy comparison."""

import hashlib
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits

from energyintel.crosswell_alarm import alarm_state, digest, episode_edges, read_json, seconds
from energyintel.crosswell_data import partition
from energyintel.data import write_json
from energyintel.evaluation import binary_metrics, select_threshold
from energyintel.experiments import baselines, draw_training, git_revision, score
from energyintel.features import METADATA, STATS


CORE = [(300, model, "M0") for model in ("dummy", "robust_z", "random_forest", "hist_gradient_boosting")]
CORE += [(length, "robust_z", "M0") for length in (60, 900)]
ABLATIONS = [(300, model, mode) for model in ("robust_z", "random_forest") for mode in ("M1", "M2", "M3")]


def columns_for(rows, sensors, mode, cfg):
    by_well = defaultdict(list)
    for row in rows:
        by_well[row["well"]].append(row)

    def coverage(group, sensor):
        return sum(i["sensors"][sensor]["finite"] - i["sensors"][sensor]["outside_declared_domain"]
                   for i in group) / sum(i["rows"] for i in group)

    pooled = {sensor: coverage(rows, sensor) for sensor in sensors}
    ranked = sorted(sensors, key=lambda name: (-pooled[name], name))
    picked = [name for name in ranked if pooled[name] >= .10]
    if mode == "M3":
        picked = [sensor for sensor in picked if np.mean([
            coverage(group, sensor) >= cfg["common_min_sensor_coverage"] for group in by_well.values()
        ]) >= cfg["common_min_well_share"]]
    picked = picked[:cfg["max_sensors"]]
    stats = {"M0": STATS, "M1": STATS[:-1], "M2": ("missing",), "M3": STATS[:-1]}[mode]
    if not picked:
        raise ValueError(f"No usable training sensors for {mode}")
    return [f"{sensor}__{stat}" for stat in stats for sensor in picked]


def percentile(raw, reference):
    return np.searchsorted(reference, raw, side="right") / len(reference)


def fit_model(train, name, columns, cfg):
    begin = perf_counter()
    normal_only = name == "robust_z"
    fitting = {"max_fit_windows": cfg["fit_cap"], "seed": cfg["seed"]}
    subset = draw_training(train, fitting, normal_only)
    normal = draw_training(train, fitting, True)
    estimator = baselines(cfg["seed"])[name]
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    with threadpool_limits(4):
        x = imputer.fit_transform(subset[columns])
        if normal_only:
            estimator.fit(x)
        else:
            estimator.fit(x, subset["label"])
        ref = np.sort(score(estimator, name, imputer.transform(normal[columns])))
    return {"model": estimator, "imputer": imputer, "reference": ref, "columns": columns, "name": name,
            "fit_seconds": perf_counter() - begin, "fit_windows": len(subset),
            "normal_reference_windows": len(ref),
            "raw_reference_quantiles": np.quantile(ref, [.5, .9, .95, .99, .999]).tolist()}


def predict(fit, frame, normal_missing):
    with threadpool_limits(4):
        raw = score(fit["model"], fit["name"], fit["imputer"].transform(frame[fit["columns"]]))
    normalized = percentile(raw, fit["reference"])
    return frame[METADATA].assign(raw_score=raw, score=normalized,
                                  missing=frame[normal_missing].mean(axis=1).to_numpy())


class Scored:
    """Validated score trace grouped by immutable instance and well IDs."""

    def __init__(self, frame, rows, cfg):
        self.frame = frame.sort_values(["instance", "timestamp"], ignore_index=True)
        self.rows = sorted(rows, key=lambda row: row["path"])
        self.by_path = {row["path"]: index for index, row in enumerate(self.rows)}
        self.wells = sorted({r["well"] for r in self.rows})
        self.well_index = np.array([self.wells.index(r["well"]) for r in self.rows])
        self.path_index = self.frame["instance"].map(self.by_path).to_numpy(dtype=int)
        self.time = seconds(self.frame["timestamp"])
        self.labels = self.frame["label"].to_numpy()
        self.values = self.frame["score"].to_numpy()
        self.step = cfg["step"]
        self.reset = np.r_[True, (np.diff(self.time) != self.step) | (np.diff(self.path_index) != 0)]
        self.event = np.array([r["onset"] is not None for r in self.rows])
        self.onset = np.array([seconds([r["onset"]])[0] if r["onset"] else 0 for r in self.rows])
        self.normal_seconds = np.array([r["phases"].get("normal", 0) for r in self.rows])
        self.event_wells = np.bincount(self.well_index[self.event], minlength=len(self.wells))
        self.nnormal = int((self.labels == 0).sum())

    def evaluate(self, threshold, k, low=None, recovery=1):
        active, triggers = alarm_state(self.values, self.reset, threshold, k, low, recovery)
        hits = np.flatnonzero(triggers & (self.labels == 1) & (self.time >= self.onset[self.path_index]))
        first = np.full(len(self.rows), np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(first, self.path_index[hits], self.time[hits])
        detected = self.event & (first < np.iinfo(np.int64).max)
        false = int((triggers & (self.labels == 0)).sum())
        normal_alarm = int((active & (self.labels == 0)).sum())
        well_hits = np.bincount(self.well_index[detected], minlength=len(self.wells))
        ok = self.event_wells > 0
        summary = {"strict": int(detected.sum()),
                   "macro": float((well_hits[ok] / self.event_wells[ok]).mean()) if ok.any() else None,
                   "fah": float(false * 3600 / self.normal_seconds.sum()) if self.normal_seconds.sum() else None,
                   "occupancy": normal_alarm / self.nnormal if self.nnormal else None}
        return summary, active, triggers, first


def choose(grid, false_cap, occupancy_cap):
    valid = [p for p in grid if p["fah"] <= false_cap and p["occupancy"] <= occupancy_cap]
    key = lambda p: (p["macro"], -p["occupancy"], -p["fah"], p["threshold"], -p["k"])
    if valid:
        return {**max(valid, key=key), "feasible": True}
    penalty = lambda p: (max(p["fah"] / false_cap - 1, 0) +
                         max(p["occupancy"] / occupancy_cap - 1, 0), tuple(-v for v in key(p)))
    return {**min(grid, key=penalty), "feasible": False}


def calibrate(validation, rows, cfg, strategies):
    oof = Scored(validation, rows, cfg)
    threshold = select_threshold(oof.labels, oof.values)
    legacy = [{**oof.evaluate(threshold, k)[0], "threshold": threshold, "k": k,
               "low": None, "recovery": 1} for k in cfg["alarm_counts"]]
    selected = {"T0": max(legacy, key=lambda p: (p["strict"] / (1 + p["fah"]), -p["fah"], -p["k"]))}
    if "T2" in strategies:
        t2 = cfg["normal_quantile"]
        selected["T2"] = {**oof.evaluate(t2, 1)[0], "threshold": t2, "k": 1, "low": None, "recovery": 1}
    grids = {}
    for policy in ("T1", "T3"):
        if policy not in strategies:
            continue
        grid = []
        for threshold in cfg["threshold_percentiles"]:
            low = threshold - cfg["release_delta"] if policy == "T3" else None
            recovery = cfg["release_count"] if low is not None else 1
            for k in cfg["alarm_counts"]:
                grid.append({**oof.evaluate(threshold, k, low, recovery)[0], "threshold": threshold,
                             "k": k, "low": low, "recovery": recovery})
        selected[policy] = choose(grid, cfg["primary_new_alarm_cap"], cfg["primary_occupancy_cap"])
        grids[policy] = {"candidates": grid, "constraints": [
            {"fah_cap": fa, "occupancy_cap": oc, **choose(grid, fa, oc)}
            for fa in cfg["new_alarm_caps"] for oc in cfg["occupancy_caps"]]}
    return selected, grids


def intersections(alarm_start, alarm_end, runs, positive_minimum):
    seconds_by_label = {0: 0, 1: 0, -1: 0}
    first_overlap = None
    for start, end in zip(alarm_start, alarm_end):
        index = np.searchsorted(runs[:, 1], start, side="right")
        while index < len(runs) and runs[index, 0] < end:
            a, b, label = runs[index]
            left = max(start, a)
            duration = min(end, b) - left
            seconds_by_label[label] += duration
            if label == 1 and duration >= positive_minimum and first_overlap is None:
                first_overlap = left + positive_minimum - 1
            index += 1
    return seconds_by_label, first_overlap


def final_metrics(scored, policy, phases, cfg):
    common, active, trigger, first = scored.evaluate(
        policy["threshold"], policy["k"], policy["low"], policy["recovery"])
    frame = scored.frame.assign(alarm=active, trigger=trigger)
    positions = np.searchsorted(scored.path_index, np.arange(len(scored.rows) + 1))
    records = []
    for j, item in enumerate(scored.rows):
        start, end = positions[j:j+2]
        t, aa, rr = scored.time[start:end], active[start:end], scored.reset[start:end]
        lab, score_values = scored.labels[start:end], scored.values[start:end]
        runs = np.asarray(phases[item["path"]])
        if len(t):
            lo, hi = episode_edges(aa, rr)
            alarm_start = t[lo]
            alarm_end = np.minimum(t[hi] + scored.step, runs[-1, 1])
            totals, overlap = intersections(alarm_start, alarm_end, runs, cfg["overlap_seconds"])
            valid_lo, valid_hi = episode_edges(np.ones(len(t), dtype=bool), rr)
            sampled, _ = intersections(t[valid_lo], np.minimum(t[valid_hi] + scored.step, runs[-1, 1]),
                                       runs, cfg["overlap_seconds"])
            seg = np.cumsum(rr)
            merged = (1 + int(np.sum((alarm_start[1:] - alarm_end[:-1] > cfg["merge_gap_seconds"]) |
                                     (seg[lo[1:]] != seg[hi[:-1]])))) if len(lo) else 0
        else:
            totals = sampled = {0: 0, 1: 0, -1: 0}
            overlap, merged = None, 0
            alarm_start = alarm_end = np.array([], dtype=int)
        is_event = bool(scored.event[j])
        onset = scored.onset[j]
        delay = int(first[j] - onset) if is_event and first[j] < np.iinfo(np.int64).max else None
        unknown_seconds = int(item["phases"].get("unlabeled", 0) + item["phases"].get("unknown", 0))
        records.append({"instance": item["path"], "well": item["well"], "event": item["event"],
                        "event_labeled": is_event, "strict_delay": delay,
                        "overlap_delay": int(overlap - onset) if is_event and overlap is not None else None,
                        "strict": delay is not None, "overlap": overlap is not None and is_event,
                        "carried": bool(is_event and np.any((alarm_start < onset) & (alarm_end > onset))),
                        "normal_windows": int((lab == 0).sum()), "positive_windows": int((lab == 1).sum()),
                        "positive_above": int(((lab == 1) & (score_values >= policy["threshold"])).sum()),
                        "normal_alarm_windows": int((aa & (lab == 0)).sum()),
                        "normal_triggers": int((trigger[start:end] & (lab == 0)).sum()),
                        "normal_seconds": int(scored.normal_seconds[j]), "unknown_seconds": unknown_seconds,
                        "normal_alarm_seconds": int(totals[0]), "unknown_alarm_seconds": int(totals[-1]),
                        "unscorable_seconds": int(item["rows"] - sum(sampled.values())),
                        "fully_active": bool(len(aa) and aa.all()), "merged": merged,
                        "durations": (alarm_end - alarm_start).tolist()})
    return frame, records, common


def safe_ratio(num, denom):
    return float(num / denom) if denom else None


def summary(frame, rows, threshold):
    sums = lambda key: sum(r[key] for r in rows)
    events = sums("event_labeled")
    delays = [r["strict_delay"] for r in rows if r["strict_delay"] is not None]
    durations = [value for r in rows for value in r["durations"]]
    windows = binary_metrics(frame["label"].to_numpy(), frame["score"].to_numpy(), threshold)
    return {**windows, "prevalence": safe_ratio(windows["positive_windows"], windows["labeled_windows"]),
            "events": events, "strict": sums("strict"), "missed": events - sums("strict"),
            "overlap": sums("overlap"), "carried": sums("carried"),
            "strict_rate": safe_ratio(sums("strict"), events), "overlap_rate": safe_ratio(sums("overlap"), events),
            "scorable_events": sum(r["event_labeled"] and r["positive_windows"] > 0 for r in rows),
            "score_coverage": safe_ratio(sums("positive_above"), sums("positive_windows")),
            "false_per_hour": safe_ratio(sums("normal_triggers") * 3600, sums("normal_seconds")),
            "normal_triggers": sums("normal_triggers"), "normal_seconds": sums("normal_seconds"),
            "occupancy": safe_ratio(sums("normal_alarm_windows"), sums("normal_windows")),
            "normal_alarm_seconds": sums("normal_alarm_seconds"), "unknown_alarm_seconds": sums("unknown_alarm_seconds"),
            "unknown_seconds": sums("unknown_seconds"), "unscorable_seconds": sums("unscorable_seconds"),
            "fully_active_files": sums("fully_active"), "files": len(rows),
            "merged_episodes": sums("merged"), "episodes": len(durations),
            "duration_p50": float(np.median(durations)) if durations else None,
            "delay_p50": float(np.median(delays)) if delays else None,
            "delay_p90": float(np.quantile(delays, .9)) if delays else None}


def run_id(cache, plan_file, config_file):
    paths = [cache / "complete.json", plan_file, config_file, Path(__file__),
             Path(__file__).with_name("crosswell_alarm.py"), Path(__file__).with_name("experiments.py"),
             Path(__file__).with_name("evaluation.py"),
             Path(__file__).parents[2] / "uv.lock"]
    hashes = {p.name: digest(p) for p in paths}
    receipt = read_json(cache / "complete.json")
    receipt.pop("feature_seconds", None)
    hashes["feature_inventory"] = hashlib.sha256(
        repr(sorted(receipt.items())).encode()
    ).hexdigest()
    identity = {**hashes, "complete.json": hashes["feature_inventory"]}
    return hashlib.sha256(str(identity).encode()).hexdigest()[:16], hashes


def configuration_complete(path):
    metrics = path / "metrics.json"
    if not metrics.is_file() or not (path / "model.joblib").is_file() or not (path / "calibration.json").is_file():
        return False
    policies = read_json(metrics)["strategies"]
    return bool(policies) and all(
        (path / f"{policy}-predictions.parquet").is_file() and (path / f"{policy}-events.json").is_file()
        for policy in policies
    )


def run_nested(cache, plan, plan_file, config_file, rows, cfg, results, folds, stage):
    name, hashes = run_id(cache, plan_file, config_file)
    out = results / name
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "run.json").exists():
        write_json(out / "run.json", {"run": name, "hashes": hashes, "git": git_revision(), "protocol": cfg,
                                      "feature_cache": cache.name})
    sensors = read_json(cache / "complete.json")["sensors"]
    phases = read_json(cache / "phase-runs.json")
    configs = CORE if stage == "core" else ABLATIONS
    for length in sorted({x[0] for x in configs}):
        frame = pd.concat([pd.read_parquet(cache / f"{p}-{length}.parquet")
                           for p in ("train", "validation", "test")], ignore_index=True)
        for fold in plan["folds"]:
            if fold["id"] not in folds:
                continue
            for _, model, mode in (x for x in configs if x[0] == length):
                tag = f"fold{fold['id']}-{length}-{model}-{mode}"
                path = out / tag
                if configuration_complete(path):
                    continue
                path.mkdir(exist_ok=True)
                begin = perf_counter()
                try:
                    execute_config(frame, rows, fold, sensors, model, mode, length, phases, cfg, path)
                    print(f"{tag}: {perf_counter() - begin:.1f}s", flush=True)
                except Exception as error:
                    write_json(path / "failure.json", {"error": repr(error)})
                    raise
        del frame
    return out


def execute_config(frame, rows, fold, sensors, model, mode, length, phases, cfg, path):
    begin = perf_counter()
    inner_fits, validation_parts = [], []
    memory = int(frame.memory_usage(index=True, deep=True).sum())
    outer_fit = partition(rows, set(fold["train"]))
    for inner in fold["inner"]:
        fit_wells, val_wells = set(inner["train"]), set(inner["validation"])
        fit_rows = partition(outer_fit, fit_wells)
        cols = columns_for(fit_rows, sensors, mode, cfg)
        missing = [name for name in columns_for(fit_rows, sensors, "M0", cfg) if name.endswith("__missing")]
        train = frame.loc[frame["well"].isin(fit_wells)]
        validation = frame.loc[frame["well"].isin(val_wells)]
        fitted = fit_model(train, model, cols, cfg)
        validation_parts.append(predict(fitted, validation, missing))
        inner_fits.append({key: fitted[key] for key in (
            "columns", "fit_windows", "normal_reference_windows", "raw_reference_quantiles", "fit_seconds")})
        del train, validation, fitted
    oof = pd.concat(validation_parts, ignore_index=True)
    if set(oof["well"]) != set(fold["train"]):
        raise ValueError("Outer training differs from OOF calibration population")
    strategies = ("T0", "T1", "T2", "T3") if mode == "M0" and length == 300 else ("T0",)
    policies, grids = calibrate(oof, outer_fit, cfg, strategies)
    columns = columns_for(outer_fit, sensors, mode, cfg)
    missing = [name for name in columns_for(outer_fit, sensors, "M0", cfg) if name.endswith("__missing")]
    final = fit_model(frame.loc[frame["well"].isin(fold["train"])], model, columns, cfg)
    write_json(path / "calibration.json", {"inner": inner_fits, "policies": policies, "grids": grids,
                "outer_training_reference": final["raw_reference_quantiles"], "outer_train_wells": fold["train"]})
    joblib.dump(final, path / "model.joblib", compress=3)
    # Outer held-out data is first scored after calibration settings are persisted.
    start = perf_counter()
    test = predict(final, frame.loc[frame["well"].isin(fold["test"])], missing)
    inference = perf_counter() - start
    test_rows = partition(rows, set(fold["test"]))
    scored = Scored(test, test_rows, cfg)
    metrics = {}
    for name, policy in policies.items():
        trace, events, _ = final_metrics(scored, policy, phases, cfg)
        trace.to_parquet(path / f"{name}-predictions.parquet", index=False)
        write_json(path / f"{name}-events.json", events)
        per_well = {}
        for well in fold["test"]:
            per_well[well] = summary(trace[trace["well"].eq(well)], [e for e in events if e["well"] == well],
                                     policy["threshold"])
        by_missing = {}
        for label, mask in (("at_most_25", trace["missing"].le(.25)), ("above_25", trace["missing"].gt(.25))):
            part = trace[mask]
            stats = binary_metrics(part["label"].to_numpy(), part["score"].to_numpy(), policy["threshold"])
            by_missing[label] = {**stats, "prevalence": safe_ratio(stats["positive_windows"], stats["labeled_windows"]),
                                 "alarm_occupancy": safe_ratio(int((part["alarm"] & part["label"].eq(0)).sum()),
                                                              stats["negative_windows"])}
        metrics[name] = {"overall": summary(trace, events, policy["threshold"]), "wells": per_well,
                         "by_missing": by_missing, "policy": policy}
    try:
        import psutil
    except ImportError:
        mem = None
    else:
        mem = psutil.Process().memory_info()
    write_json(path / "metrics.json", {"fold": fold["id"], "window": length, "model": model, "mode": mode,
               "features": columns, "test_wells": fold["test"], "wall_seconds": perf_counter() - begin,
               "process_rss_bytes": getattr(mem, "rss", None),
               "process_peak_rss_bytes": getattr(mem, "peak_wset", None),
               "fold_feature_frame_bytes": memory, "seconds_fit": final["fit_seconds"] + sum(
                   inner["fit_seconds"] for inner in inner_fits), "test_score_seconds": inference,
               "model_bytes": (path / "model.joblib").stat().st_size, "strategies": metrics})
