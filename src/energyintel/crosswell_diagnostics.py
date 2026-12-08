"""Retrospective, non-fitting diagnostics at the file, well and physical-time levels."""

from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance

from energyintel.crosswell import safe_ratio
from energyintel.crosswell_alarm import BASELINE, episode_edges, read_json, seconds
from energyintel.evaluation import binary_metrics


def sweep(intervals):
    """Lengths for each active combination of labels on a shared time axis."""
    events = {}
    for start, end, code in intervals:
        events.setdefault(start, Counter())[code] += 1
        events.setdefault(end, Counter())[code] -= 1
    active, totals = Counter(), Counter()
    for left, right in zip(sorted(events), sorted(events)[1:]):
        active.update(events[left])
        key = tuple(sorted(code for code, count in active.items() if count > 0))
        totals[key] += right - left
    return totals


def shared_seconds(rows):
    changes = Counter()
    for row in rows:
        changes[seconds([row["first"]])[0]] += 1
        changes[seconds([row["last"]])[0] + 1] -= 1
    depth, shared, repeats = 0, 0, 0
    t = sorted(changes)
    for a, b in zip(t, t[1:]):
        depth += changes[a]
        if depth > 1:
            shared += b - a
            repeats += (depth - 1) * (b - a)
    return shared, repeats


def physical_time(rows, phases, trace, step):
    records = []
    for well, part in trace.groupby("well"):
        selected = [item for item in rows if item["well"] == well]
        intervals = [list(x) for item in selected for x in phases[item["path"]]]
        ends = {item["path"]: phases[item["path"]][-1][1] for item in selected}
        for instance, group in part.groupby("instance"):
            group = group.sort_values("timestamp")
            t = seconds(group["timestamp"])
            a, b = episode_edges(group["alarm"].to_numpy(), np.r_[True, np.diff(t) != step])
            intervals.extend((int(t[i]), min(int(t[j] + step), ends[instance]), 2) for i, j in zip(a, b))
        union = sweep(intervals)
        seconds_with = lambda label, alarm: sum(count for codes, count in union.items()
            if label in codes and (2 in codes) == alarm and not ({0, 1} <= set(codes)))
        normal = seconds_with(0, False) + seconds_with(0, True)
        uncertain = sum(count for codes, count in union.items() if {-1} <= set(codes) and 0 not in codes and 1 not in codes)
        conflict = sum(count for codes, count in union.items() if {0, 1} <= set(codes))
        transitions = part.loc[part["trigger"] & part["label"].eq(0), "timestamp"].nunique()
        records.append({"well": well, "normal_s": normal, "normal_alarm_s": seconds_with(0, True),
                        "positive_s": seconds_with(1, False) + seconds_with(1, True),
                        "positive_alarm_s": seconds_with(1, True),
                        "unlabeled_only_s": uncertain, "binary_conflict_s": conflict,
                        "distinct_normal_trigger_times": int(transitions)})
    return pd.DataFrame(records)


def overlap_report(project, reports, rows, phases, baseline=BASELINE):
    pairs = pd.read_csv(reports / "overlap-pairs.csv")
    well_counts = []
    for well in sorted({r["well"] for r in rows}):
        shared, repeats = shared_seconds([r for r in rows if r["well"] == well])
        well_counts.append({"well": well, "shared_physical_s": shared, "redundant_file_s": repeats})
    pd.DataFrame(well_counts).to_csv(reports / "overlap-by-well.csv", index=False)
    frozen = read_json(project / "results/metrics" / baseline / "300-robust_z.json")
    trace = pd.read_parquet(project / "results/predictions" / baseline / "300-robust_z.parquet")
    test = set(trace["instance"])
    physical = physical_time([r for r in rows if r["path"] in test], phases, trace, 30)
    physical.to_csv(reports / "overlap-physical-test.csv", index=False)
    totals = physical.select_dtypes("number").sum()
    # Deduplicate only equally timed and labeled decisions with the exact same
    # score. The physical-time sensitivity above handles shifted window grids.
    known = trace[trace["label"].ge(0)].copy()
    unique = known.drop_duplicates(["well", "timestamp", "label", "score"])
    stats = binary_metrics(unique["label"].to_numpy(), unique["score"].to_numpy(), frozen["threshold"])
    pair = pairs.select_dtypes("number").sum()
    text = f"""# 同井重叠与去重敏感性

全量实读 {len(pairs)} 对同井重叠文件，配对合计 {pair['overlap_seconds']:,} 秒。按井合并时间轴后，有 {sum(x['shared_physical_s'] for x in well_counts):,} 个物理秒被至少两个文件引用。重复引用比时间轴多出 {sum(x['redundant_file_s'] for x in well_counts):,} 行秒。

共同有读数的传感器单元 {pair['both_sensor_cells']:,} 个，数值冲突 {pair['unequal_sensor_cells']:,} 个。两边的全传感器向量和缺失位置完全一致且至少一列有读数的重叠为 {pair['exact_sensor_seconds']:,} 配对秒。共同有事件标签的时间只有 {pair['joint_labeled_seconds']:,} 配对秒，其中标签冲突 {pair['conflicting_label_seconds']:,} 秒。同秒同传感器明确重复并且标签一致的配对为 {pair['confirmed_repeat_seconds']:,} 秒。缺少标签的片段保留未知。

原固定测试集的去重敏感性合并同井同秒的报警状态，使用至少一份已标注观测确定相应物理阶段，排除相互冲突的已知二元标签。报警并集占正常时长 {totals['normal_alarm_s']:,}/{totals['normal_s']:,} 秒，阳性重叠报警 {totals['positive_alarm_s']:,}/{totals['positive_s']:,} 秒。原触发记录合并到 {totals['distinct_normal_trigger_times']} 个不同正常时间点。此口径保留重复视角曾产生的报警，时间重叠不等同于记录合并后重跑一套模型。

原固定测试的同井、同时刻、同已知标签和同分数窗口由 {len(known):,} 变为 {len(unique):,}，AP 为 {stats['average_precision']:.4f}。不同文件的窗口网格与历史上下文可能不同。

同井正标签时间跨度重叠 {int(pairs['positive_span_overlap'].sum())} 对，其中目录事件相同 {int((pairs['positive_span_overlap'] & pairs['event_directory_agrees']).sum())} 对。正标签跨度包含段内间隔。公开资料缺少可确认物理事件身份的 ID，事件分母继续按文件保留，不合并推测属于同一事件的记录。

[逐对证据](overlap-pairs.csv) · [逐井时间轴](overlap-by-well.csv) · [原测试集物理时段](overlap-physical-test.csv)
"""
    (reports / "overlap-analysis.md").write_text(text, encoding="utf-8")


def distribution(cache, plan, audit, rows, reports, well_results=None):
    frame = pd.read_parquet(cache / "sensor-samples.parquet")
    fields = ["P-TPT", "T-TPT", "P-PDG", "T-PDG", "P-ANULAR"]
    folds = {well: fold for fold in plan["folds"] for well in fold["test"]}
    profile, distances = [], []
    for well, sample in frame.groupby("well"):
        info = audit["by_well"][well]
        well_rows = [item for item in rows if item["well"] == well]
        pieces = {"well": well, "instances": info["instances"], "raw_rows": info["rows"],
                  "events": sum(item["onset"] is not None for item in well_rows),
                  "events_by_directory": dict(Counter(item["event"] for item in well_rows)),
                  **{f"{key}_share": value for key, value in info["phase_shares"].items()},
                  "state_sample_counts": {str(k): int(v) for k, v in sample["state"].value_counts(dropna=False).items()}}
        train = frame[frame["well"].isin(folds[well]["train"])]
        for sensor, stat in info["sensors"].items():
            profile.append({**pieces, "sensor": sensor, "missing": stat["missing_share"],
                "valid_coverage": (stat["finite"] - stat["outside_declared_domain"]) / info["rows"],
                "constant_instance_share": stat["constant"] / info["instances"],
                "extreme_share": stat["outside_declared_domain"] / info["rows"]})
        for phase in ("normal", "transient", "anomaly"):
            for name in fields:
                x = train.loc[train["phase"].eq(phase), name].dropna().to_numpy()
                y = sample.loc[sample["phase"].eq(phase), name].dropna().to_numpy()
                sd = np.sqrt((x.var() + y.var()) / 2) if len(x) and len(y) else 0
                iqr = np.diff(np.quantile(x, [.25, .75]))[0] if len(x) else 0
                distances.append({"well": well, "fold": folds[well]["id"], "phase": phase, "sensor": name,
                   "train_n": len(x), "test_n": len(y),
                   "train_p10": np.quantile(x, .10) if len(x) else None,
                   "train_median": np.median(x) if len(x) else None,
                   "train_p90": np.quantile(x, .90) if len(x) else None,
                   "test_p10": np.quantile(y, .10) if len(y) else None,
                   "test_median": np.median(y) if len(y) else None,
                   "test_p90": np.quantile(y, .90) if len(y) else None,
                   "smd": (y.mean() - x.mean()) / sd if sd else None,
                   "wasserstein_train_iqr": wasserstein_distance(x, y) / iqr if iqr and len(y) else None})
    profiles, shifts = pd.DataFrame(profile), pd.DataFrame(distances)
    profiles.to_csv(reports / "well-sensor-profiles.csv", index=False)
    shifts.to_csv(reports / "distribution-distances.csv", index=False)
    lines = ["# 油井分布偏移", "",
             "每个文件确定性抽取每 60 秒一条真实观测。压力使用 Pa、温度使用 °C。"
             "按原始阶段分别与对应外层训练井比较，参考分位数与均值差只用于事后诊断。"
             "归一化 Wasserstein 的单位为对应训练分布 IQR，IQR 为零或缺乏读数时留空。"
             "传感器覆盖、恒定实例、极端值、事件构成和工况见明细。"]
    if well_results is not None:
        normal = shifts[shifts["phase"].eq("normal")].groupby("well")["wasserstein_train_iqr"].median()
        joined = well_results.set_index("well").join(normal.rename("normal_shift"))
        lines += ["", "以 300 秒 Robust Z M0/T0 折外结果衡量，正常阶段五个测点的标准化距离中位数与逐井指标作 Spearman 描述比较。"]
        for name in ("average_precision", "strict_rate", "occupancy", "false_per_hour"):
            v = joined[[name, "normal_shift"]].dropna()
            rho = spearmanr(v[name], v["normal_shift"]).statistic if len(v) >= 3 else np.nan
            lines.append(f"- {name} 的 ρ 为 {rho:.3f}，纳入 {len(v)} 井。")
        lines += ["", "四口重点井的外层结果", "", "| 井 | AP | 严格命中 | 正常占用 |", "|---|---:|---:|---:|"]
        for well in ("WELL-00010", "WELL-00001", "WELL-00024", "WELL-00020"):
            r = joined.loc[well]
            ap = f"{r.average_precision:.3f}" if pd.notna(r.average_precision) else "不可计算"
            lines.append(f"| {well} | {ap} | {int(r.strict)}/{int(r.events)} | {r.occupancy:.1%} |")
        lines += ["", "距离、缺失与运行状态可能共同变化，井级观察相关不能推断物理因果。"]
    lines += ["", "[逐井传感器和工况](well-sensor-profiles.csv) · [分阶段距离](distribution-distances.csv)"]
    (reports / "distribution-shift.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return profiles, shifts
