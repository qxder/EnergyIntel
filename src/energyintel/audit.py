"""Per-instance data audit with dataset-wide and per-well denominators."""

import hashlib
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from energyintel.data import COMMIT, VERSION, checksum, git_tree, identity, read_config, write_json


def local_inventory(root, scope):
    tree = git_tree(root)
    expected = {path: oid for path, oid in tree.items() if path.endswith(".parquet")}
    if scope == "sample":
        from energyintel.data import SAMPLES
        paths = SAMPLES
    else:
        paths = [path for path in expected if (root / path).is_file()]
        if scope == "full" and len(paths) != len(expected):
            raise ValueError(f"Complete inventory required. Found {len(paths)}/{len(expected)}")
    if not paths:
        raise ValueError("No local 3W files match the requested scope")
    metadata_hash = checksum((root / "dataset/dataset.ini").read_bytes())[0]
    if metadata_hash != tree["dataset/dataset.ini"]:
        raise ValueError("Local dataset.ini does not match the pinned commit")
    return [(path, expected[path]) for path in sorted(paths)], len(expected)


def label_counts(values):
    return {str(int(key)) if pd.notna(key) else "unlabeled": int(count)
            for key, count in values.value_counts(dropna=False).items()}


def variable_summary(values, definitions):
    stats = {}
    for name, values_column in values.items():
        array = values_column.to_numpy(dtype=np.float64, na_value=np.nan)
        valid = array[np.isfinite(array)]
        low = float(valid.min()) if valid.size else None
        high = float(valid.max()) if valid.size else None
        if name.startswith("ESTADO-"):
            domain = np.count_nonzero(~np.isin(valid, [0, 0.5, 1]))
        elif definitions[name].endswith("[%]"):
            domain = np.count_nonzero((valid < 0) | (valid > 100))
        else:
            domain = 0
        stats[name] = {"missing": int(np.isnan(array).sum()), "infinite": int(np.isinf(array).sum()),
                       "outside_declared_domain": int(domain), "finite": int(valid.size),
                       "constant": bool(valid.size and low == high),
                       "min": low, "max": high, "sum": float(valid.sum())}
    return stats


def scan_instance(root, path, oid, definitions, phases):
    file = root / path
    content = file.read_bytes()
    blob, sha256 = checksum(content)
    if blob != oid:
        raise ValueError(f"File differs from pinned source: {path}")
    table = pq.read_table(file)
    columns = ["timestamp", "class", "state", *definitions]
    if set(table.column_names) != set(columns) or not table.num_rows:
        raise ValueError(f"Unexpected schema or empty instance: {path}")
    # Use Arrow's physical time column. The Pandas metadata names this column
    # as its stored time index.
    frame = table.to_pandas(ignore_metadata=True)
    times = frame["timestamp"]
    phases_observed = frame["class"].map(phases)
    phases_observed = phases_observed.where(phases_observed.notna(),
                                           np.where(frame["class"].isna(), "unlabeled", "unknown"))
    ordered = times.dropna().sort_values().drop_duplicates()
    delta = ordered.diff().dt.total_seconds().dropna()
    active = times[phases_observed.isin(["transient", "anomaly"])]
    steady = times[phases_observed.eq("anomaly")]
    event, source, well = identity(path)
    # Hash normalized timestamp/sensor content independently of labels and
    # Parquet writer metadata to identify exact repeated inputs across groups.
    series_hash = hashlib.sha256(
        pd.util.hash_pandas_object(frame[["timestamp", *definitions]], index=False)
        .to_numpy(dtype="<u8").tobytes()
    ).hexdigest()
    return {
        "path": path, "event": event, "source": source, "well": well, "bytes": len(content),
        "sha256": sha256, "git_blob": oid, "series_sha256": series_hash, "rows": len(frame),
        "first": ordered.iloc[0].isoformat() if len(ordered) else None,
        "last": ordered.iloc[-1].isoformat() if len(ordered) else None,
        "span_seconds": float((ordered.iloc[-1] - ordered.iloc[0]).total_seconds()) if len(ordered) else None,
        "onset": active.min().isoformat() if active.notna().any() else None,
        "last_positive": active.max().isoformat() if active.notna().any() else None,
        "steady_onset": steady.min().isoformat() if steady.notna().any() else None,
        "positive_span_seconds": float((active.max() - active.min()).total_seconds()) if active.notna().any() else None,
        "class": label_counts(frame["class"]), "state": label_counts(frame["state"]),
        "phases": {str(key): int(count) for key, count in phases_observed.value_counts().items()},
        "timestamp_missing": int(times.isna().sum()),
        "timestamp_duplicate_rows": int(times[times.notna()].duplicated().sum()),
        "timestamp_backward_steps": int((times.diff().dt.total_seconds() < 0).sum()),
        "intervals_outside_1s": int((delta != 1).sum()),
        "modal_interval_seconds": float(delta.mode().iloc[0]) if len(delta) else None,
        "sensors": variable_summary(frame[list(definitions)], definitions),
        "physical_schema": {field.name: str(field.type) for field in table.schema},
    }


def summarize(instances, definitions):
    rows = sum(item["rows"] for item in instances)
    phases = Counter()
    for item in instances:
        phases.update(item["phases"])
    sensors = {}
    for name in definitions:
        stats = [item["sensors"][name] for item in instances]
        sums = {key: sum(stat[key] for stat in stats) for key in (
            "missing", "infinite", "outside_declared_domain", "finite", "constant", "sum"
        )}
        sensors[name] = {**sums, "missing_share": sums["missing"] / rows,
                         "mean": sums["sum"] / sums["finite"] if sums["finite"] else None}
    return {"instances": len(instances), "rows": rows, "phases": dict(phases),
            "phase_shares": {key: phases[key] / rows for key in (
                "normal", "transient", "anomaly", "unlabeled", "unknown"
            )}, "sensors": sensors}


def write_summary(report, output):
    summary = report["total"]
    lines = ["# 3W 数据质量审计", "",
             f"版本 `{VERSION}`，固定提交 `{COMMIT}`。",
             f"本次范围为 **{report['scope']}**，扫描 {summary['instances']:,} / "
             f"{report['expected_parquet_files']:,} 个固定树中的 Parquet，"
             f"{summary['rows']:,} 条观测，覆盖 {len(report['by_well'])} 口真实井。", "",
             "| 来源 | 实例 | 观测 | 正常 | 过渡 | 异常 | 空标签 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, counts in report["by_source"].items():
        label = counts["phases"]
        lines.append(f"| {name} | {counts['instances']:,} | {counts['rows']:,} | "
                     + " | ".join(f"{label.get(key, 0):,}" for key in (
                         "normal", "transient", "anomaly", "unlabeled"
                     )) + " |")
    lines += ["", "阶段比例的分母是各范围的全部观测，包括未标注记录。事件文件目录、"
              "逐点 class 与工况 state 各自保留。审计逐文件读取并校验哈希，保留原始行。"
              "测量域只对官方提供离散取值的阀门状态和开度百分比实施范围检查。", "",
              "| 变量 | 缺失 | 非有限 | 超出声明域 | 恒定实例 |",
              "|---|---:|---:|---:|---:|"]
    for name, stats in summary["sensors"].items():
        lines.append(f"| {name} | {stats['missing_share']:.2%} | {stats['infinite']:,} | "
                     f"{stats['outside_declared_domain']:,} | {stats['constant']:,} |")
    time = report["timestamp_issues"]
    lines += ["", f"缺失时间戳 {time['timestamp_missing']:,} 个，重复时间行 "
              f"{time['timestamp_duplicate_rows']:,} 条，倒序步 {time['timestamp_backward_steps']:,} 个，"
              f"排序去重后有 {time['intervals_outside_1s']:,} 个间隔偏离 1 秒。",
              f"同井文件时间范围重叠 {len(report['same_well_overlaps']):,} 对，"
              f"内容指纹重复 {len(report['identical_series']):,} 组。区间重叠用于标记后续去重检查。", "",
              "| 事件 | 实例 | 有已标注异常的实例 | 正常段及异常段整体时长中位数（秒） |",
              "|---|---:|---:|---:|"]
    for event in report["events"].values():
        duration = event["median_instance_span_seconds"]
        duration = "不可计算" if duration is None else f"{duration:,.1f}"
        lines.append(f"| {event['name']} | {event['instances']} | {event['labeled_positive_instances']} | {duration} |")
    lines += ["", "各实例阶段计数、标注异常跨度、工况、变量覆盖、哈希和时间范围见同名 JSON。"]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def audit(root, output, scope="full"):
    inventory, expected = local_inventory(root, scope)
    events, phases, definitions = read_config(root)
    instances = [scan_instance(root, name, oid, definitions, phases) for name, oid in inventory]
    sources, wells, hashes, event_groups = (defaultdict(list) for _ in range(4))
    for instance in instances:
        sources[instance["source"]].append(instance)
        event_groups[instance["event"]].append(instance)
        hashes[instance["series_sha256"]].append(instance["path"])
        if instance["well"]:
            wells[instance["well"]].append(instance)
    overlaps = [[a["path"], b["path"]] for group in wells.values()
                for a, b in combinations(group, 2)
                if a["first"] and b["first"] and max(a["first"], b["first"]) <= min(a["last"], b["last"])]
    event_summary = {}
    for event, name in events.items():
        group = event_groups[event]
        spans = [i["span_seconds"] for i in group if i["span_seconds"] is not None]
        event_summary[event] = {"name": name, "instances": len(group),
                                "labeled_positive_instances": sum(i["onset"] is not None for i in group),
                                "median_instance_span_seconds": float(np.median(spans)) if spans else None}
    report = {
        "scope": scope, "complete": len(inventory) == expected, "upstream_commit": COMMIT,
        "version": VERSION, "expected_parquet_files": expected,
        "verified_parquet_bytes": sum(i["bytes"] for i in instances),
        "total": summarize(instances, definitions), "events": event_summary,
        "by_source": {source: summarize(group, definitions) for source, group in sources.items()},
        "by_well": {well: summarize(group, definitions) for well, group in sorted(wells.items())},
        "timestamp_issues": {key: sum(i[key] for i in instances) for key in (
            "timestamp_missing", "timestamp_duplicate_rows", "timestamp_backward_steps", "intervals_outside_1s"
        )}, "same_well_overlaps": overlaps, "identical_series": [v for v in hashes.values() if len(v) > 1],
        "instances": instances,
    }
    write_json(output, report)
    write_summary(report, output.with_suffix(".md"))
    return report
