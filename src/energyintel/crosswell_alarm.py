"""Alarm evaluation and read-only audit of v0.1.0."""

import hashlib
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from energyintel.data import read_config, write_json
from energyintel.evaluation import alarm_runs, binary_metrics

BASELINE = "14f599e0cf334195"
PREPARED = "4d35559712bfbbca"


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze(project, experiment):
    paths = [project / name for name in ("configs/baseline.toml", "reports/research-report.md",
              "reports/baseline-metrics.json", "docs/validation-v0.1.0.md")]
    for name, pattern, count in (
        ("models", "*.joblib", 18), ("predictions", "*.parquet", 18),
        ("metrics", "[0-9]*.json", 18), ("metrics", "events/*.json", 18),
        ("experiments", "*.json", 19),
    ):
        found = sorted((project / "results" / name / BASELINE).glob(pattern))
        if len(found) != count:
            raise ValueError(f"Incomplete historical {name} for {BASELINE}")
        paths.extend(found)
    paths.extend(sorted((project / "data/processed" / PREPARED).glob("*.*")))
    artifact = {"baseline_git": "fa25418", "training_git": "4fa0bd2", "run": BASELINE,
                "prepared": PREPARED, "storage": "in-place, content-addressed references",
                "files": {p.relative_to(project).as_posix(): {"bytes": p.stat().st_size, "sha256": digest(p)}
                          for p in paths}}
    path = experiment / "baseline-v0.1.0.json"
    if path.exists():
        frozen = read_json(path)
        if set(frozen["files"]) != set(artifact["files"]):
            raise ValueError("Historical artifact inventory differs from the frozen record")
        for name, actual in artifact["files"].items():
            expected = frozen["files"][name]
            if actual == expected:
                continue
            if not name.startswith(("configs/", "reports/", "docs/")):
                raise ValueError(f"Historical artifact differs: {name}")
            lf = (project / name).read_bytes().replace(b"\r\n", b"\n")
            variants = (lf, lf.replace(b"\n", b"\r\n"))
            if not any(len(value) == expected["bytes"] and
                       hashlib.sha256(value).hexdigest() == expected["sha256"] for value in variants):
                raise ValueError(f"Historical text differs: {name}")
    if not path.exists():
        write_json(path, artifact)


def lengths(mask, reset):
    i = np.arange(len(mask))
    last_break = np.maximum.accumulate(np.where(~mask, i, np.where(reset, i - 1, -1)))
    return i - last_break


def alarm_state(score, reset, threshold, confirm, release_threshold=None, release_count=1):
    if not len(score):
        return np.array([], dtype=bool), np.array([], dtype=bool)
    high = np.isfinite(score) & (score >= threshold)
    if release_threshold is None:
        run = lengths(high, reset)
        return run >= confirm, run == confirm
    clear = np.isfinite(score) & (score < release_threshold)
    i = np.arange(len(score))
    start = lengths(high, reset) >= confirm
    stop = (lengths(clear, reset) >= release_count) | ~np.isfinite(score)
    last_on = np.maximum.accumulate(np.where(start, i, -1))
    last_off = np.maximum.accumulate(np.maximum(np.where(stop, i, -1), np.where(reset, i - 1, -1)))
    active = last_on > last_off
    return active, active & (reset | ~np.r_[False, active[:-1]])


def episode_edges(active, reset):
    return (np.flatnonzero(active & (reset | ~np.r_[False, active[:-1]])),
            np.flatnonzero(active & (np.r_[reset[1:], True] | ~np.r_[active[1:], False])))


def episodes(times, active, reset, step, merge_gap):
    starts, ends = episode_edges(active, reset)
    if not len(starts):
        return np.array([], dtype=int), 0
    durations = times[ends] - times[starts] + step
    segment = np.cumsum(reset)
    merged = 1 + np.sum(
        (times[starts[1:]] - times[ends[:-1]] - step > merge_gap) |
        (segment[starts[1:]] != segment[ends[:-1]])
    )
    return durations, int(merged)


def seconds(timestamps):
    return np.asarray(timestamps, dtype="datetime64[s]").astype("int64")


def label_exposure(times, raw_times, phases, step):
    end = np.minimum(times + step, np.r_[times[1:], times[-1] + step]) if len(times) else times
    a, b = np.searchsorted(raw_times, times), np.searchsorted(raw_times, end)
    out = []
    for phase in (0, 1, -1):
        c = np.r_[0, np.cumsum(phases == phase)]
        out.append(c[b] - c[a])
    return np.stack(out, axis=1)


def diagnose(scored, raw, item, threshold, step, persistence, minimum):
    time = seconds(scored["timestamp"])
    labels = scored["label"].to_numpy()
    raw_time = seconds(raw["timestamp"])
    onset = seconds([item["onset"]])[0]
    raw_label = raw["phase"].map({"normal": 0, "transient": 1, "anomaly": 1}).fillna(-1).to_numpy()
    high = scored["score"].to_numpy() >= threshold
    active, trigger_idx = alarm_runs(time, high, step, persistence)
    triggers = np.zeros(len(time), dtype=bool)
    triggers[trigger_idx] = True
    if not np.array_equal(active, scored["alarm"]) or not np.array_equal(triggers, scored["trigger"]):
        raise ValueError(f"Historical trigger trace differs: {item['instance']}")
    positive = labels == 1
    strict = np.flatnonzero(triggers & positive & (time >= onset))
    reset = np.r_[True, np.diff(time) != step] if len(time) else time.astype(bool)
    durations, merged = episodes(time, active, reset, step, 60) if len(time) else ([], 0)
    shown = label_exposure(time, raw_time, raw_label, step)
    last = np.searchsorted(time, raw_time, side="right") - 1
    valid = last >= 0
    if len(time):
        index = last.clip(min=0)
        valid &= raw_time - time[index] < step
        alarm_seconds = valid & active[index]
    else:
        alarm_seconds = valid
    overlap_run = lengths(alarm_seconds & (raw_label == 1), np.r_[True, np.diff(raw_time) != 1])
    overlap = np.flatnonzero(overlap_run >= minimum)
    inside = np.flatnonzero(active & positive)
    carried = bool(alarm_seconds[np.searchsorted(raw_time, onset)] and np.any(triggers & (time < onset)))
    causes = []
    if not positive.any():
        causes.append("D")
    if positive.any() and not (high & positive).any():
        causes.append("A")
    if (high & positive).any() and not inside.size:
        causes.append("B")
    if carried:
        causes.append("C")
    if (raw_label == 1).sum() < persistence * step:
        causes.append("E")
    if len(time) and onset < time[0]:
        causes.append("F")
    if inside.size and not strict.size and not carried:
        causes.append("G")
    if not strict.size and not causes:
        causes.append("H")
    raw_phase = raw["phase"].to_numpy()
    boundaries = np.r_[0, np.flatnonzero(raw_phase[1:] != raw_phase[:-1]) + 1, len(raw_phase)]
    intervals = [{"phase": raw_phase[a], "first": str(pd.Timestamp(raw_time[a], unit="s")),
                  "last": str(pd.Timestamp(raw_time[b-1], unit="s"))}
                 for a, b in zip(boundaries[:-1], boundaries[1:])]
    return {"instance": item["instance"], "well": item["well"], "event": item["event"],
            "onset": item["onset"], "steady_onset": item["steady_onset"],
            "phase_intervals": json.dumps(intervals, ensure_ascii=False),
            "threshold": threshold, "confirm": persistence, "strict": bool(strict.size),
            "overlap": bool(overlap.size), "carried_at_onset": carried,
            "first_alarm": str(pd.Timestamp(time[trigger_idx[0]], unit="s")) if trigger_idx.size else None,
            "first_positive_alarm": str(pd.Timestamp(time[inside[0]], unit="s")) if inside.size else None,
            "strict_delay_s": int(time[strict[0]] - onset) if strict.size else None,
            "overlap_delay_s": int(raw_time[overlap[0]] - onset) if overlap.size else None,
            "positive_windows": int(positive.sum()), "positive_above": int((high & positive).sum()),
            "positive_active": int((active & positive).sum()), "scorable_normal_s": int(shown[:, 0].sum()),
            "normal_alarm_s": int((alarm_seconds & (raw_label == 0)).sum()),
            "unknown_alarm_s": int((alarm_seconds & (raw_label == -1)).sum()),
            "merged_alarms": merged, "max_alarm_grid_s": int(max(durations, default=0)),
            "primary_reason": "" if strict.size else causes[0],
            "other_reasons": "" if strict.size else "|".join(causes[1:])}


def baseline_audit(project, raw, reports, experiment, minimum, baseline=BASELINE, traces=None):
    if baseline == BASELINE:
        freeze(project, experiment)
    reports.mkdir(parents=True, exist_ok=True)
    metrics = project / "results/metrics" / baseline
    pred = project / "results/predictions" / baseline
    tag = "300-robust_z"
    frozen = read_json(metrics / f"{tag}.json")
    step = frozen["window_step_seconds"]
    original = read_json(metrics / "events" / f"{tag}.json")
    trace = pd.read_parquet(pred / f"{tag}.parquet")
    actual = binary_metrics(trace["label"].to_numpy(), trace["score"].to_numpy(), frozen["threshold"])
    if actual != frozen["test_windows"]:
        raise ValueError("Historical window metrics differ from saved predictions")
    _, mapping, _ = read_config(raw)
    groups = dict(tuple(trace.groupby("instance", sort=False)))
    audit, phase_traces = [], []
    for base in original:
        if not base["onset"]:
            continue
        raw_frame = pq.read_table(raw / base["instance"], columns=["timestamp", "class"]).to_pandas(
            ignore_metadata=True)
        raw_frame["phase"] = raw_frame["class"].map(mapping).fillna("unlabeled")
        part = groups.get(base["instance"], trace.iloc[:0]).sort_values("timestamp")
        record = diagnose(part, raw_frame, base, frozen["threshold"], step,
                          frozen["persistence_windows"], minimum)
        if record["strict"] != base["detected"] or record["strict_delay_s"] != base["delay_seconds"]:
            raise ValueError(f"Historical event metrics differ for {base['instance']}")
        audit.append(record)
        phase = raw_frame.set_index("timestamp")["phase"].reindex(part["timestamp"]).array
        phase_traces.append(part.assign(phase=phase, above=part["score"] >= frozen["threshold"],
                                       threshold=frozen["threshold"]))
    detail = pd.DataFrame(audit)
    detail.to_csv(reports / "alarm-audit.csv", index=False)
    traces = traces or project / "results/v0.2.0/alarm-traces.parquet"
    traces.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(phase_traces, ignore_index=True).to_parquet(traces)
    misses = detail[~detail["strict"]]
    counts = misses["primary_reason"].value_counts().to_dict()
    wells = detail.groupby("well")["strict"].agg(["sum", "count"])
    macro = float((wells["sum"] / wells["count"]).mean())
    without = detail[detail["well"] != "WELL-00010"]["strict"]
    dummy = pd.read_parquet(pred / "300-dummy.parquet")
    normal = trace["label"].eq(0)
    dn = dummy["label"].eq(0)
    result = {"events": len(detail), "strict": int(detail["strict"].sum()),
              "overlap": int(detail["overlap"].sum()), "carried": int(detail["carried_at_onset"].sum()),
              "misses": len(misses), "miss_reasons": counts, "macro": macro, "macro_wells": len(wells),
              "without_well_10": [int(without.sum()), len(without)],
              "normal_active": int((normal & trace["alarm"]).sum()), "normal_windows": int(normal.sum()),
              "dummy_normal_active": int((dn & dummy["alarm"]).sum()),
              "dummy_normal_triggers": int((dn & dummy["trigger"]).sum()),
              "dummy_normal_windows": int(dn.sum())}
    write_json(reports / "alarm-audit-summary.json", result)
    descriptions = {"A": "异常窗口未超阈", "B": "超阈但未形成报警", "C": "前序报警延续",
                    "D": "无可评分正窗", "E": "事件短", "F": "启动边界", "G": "标签或未知区间",
                    "H": "其余已记录原因"}
    lines = ["# v0.1.0 报警复核", "",
             f"归档预测复算窗口指标及 {len(detail)} 个事件的严格命中、延迟，均与原产物相符。",
             f"严格命中 {result['strict']}/{len(detail)}，等权井平均 {macro:.2%}（{len(wells)} 井）。"
             f"敏感性分析中排除 WELL-00010 后为 {int(without.sum())}/{len(without)}。",
             f"重叠达到 {minimum} 秒的事件 {result['overlap']} 个，事件起点已有报警 {result['carried']} 个。",
             f"正常报警窗为 {result['normal_active']}/{result['normal_windows']}。"
             f"Dummy 的正常新触发为 {result['dummy_normal_triggers']} 次，"
             f"正常报警窗却为 {result['dummy_normal_active']}/{result['dummy_normal_windows']}。",
             "旧版新误报只计标签为正常的触发点。持续状态另计。18 项配置共享同一个固定测试集。",
             "", "| 原漏检主因 | 实例 |", "|---|---:|"]
    lines.extend(f"| {k} {v} | {counts.get(k, 0)} |" for k, v in descriptions.items())
    lines += ["", f"逐事件见 [{len(detail)} 个实例与阶段区间](alarm-audit.csv)。"
              f"窗口级分数、阶段与报警状态保存在 {traces.relative_to(project).as_posix()}。"]
    (reports / "alarm-audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
