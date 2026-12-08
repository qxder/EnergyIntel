"""Aggregate held-out observations and generate the v0.2.0 research records."""

import json
from collections import defaultdict

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from energyintel.crosswell import ABLATIONS, CORE, safe_ratio
from energyintel.crosswell_alarm import BASELINE, read_json
from energyintel.crosswell_diagnostics import distribution, overlap_report, physical_time
from energyintel.data import read_config, write_json
from energyintel.evaluation import binary_metrics


def bootstrap(values, seed, reps):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0, "mean": None, "low": None, "high": None}
    draws = np.random.default_rng(seed).choice(v, (reps, len(v)), replace=True).mean(axis=1)
    return {"n": len(v), "mean": float(v.mean()), "low": float(np.quantile(draws, .025)),
            "high": float(np.quantile(draws, .975))}


def fmt(value, digits=3):
    return "不可计算" if value is None or pd.isna(value) else f"{value:.{digits}f}"


def collect(run, cfg):
    files = sorted(run.glob("fold*/metrics.json"))
    expected = cfg["outer_folds"] * (len(CORE) + len(ABLATIONS))
    if len(files) != expected:
        raise ValueError(f"Expected {expected} completed fold-model configurations, found {len(files)}")
    folds, wells, calibrations, slices, grouped = [], [], [], [], defaultdict(list)
    raw = []
    for path in files:
        conf = read_json(path)
        raw.append(conf)
        name = {key: conf[key] for key in ("fold", "window", "model", "mode")}
        for strategy, value in conf["strategies"].items():
            spec = {**name, "strategy": strategy}
            folds.append({**spec, **value["overall"], "threshold": value["policy"]["threshold"],
                          "confirmation": value["policy"]["k"], "calibration_feasible":
                          value["policy"].get("feasible"), "validation_false_per_hour": value["policy"]["fah"],
                          "validation_occupancy": value["policy"]["occupancy"]})
            wells.extend({**spec, "well": well, **s} for well, s in value["wells"].items())
            slices.extend({**spec, "slice": s, **v} for s, v in value["by_missing"].items())
            grouped[(conf["window"], conf["model"], conf["mode"], strategy)].append(path.parent)
        diag = read_json(path.parent / "calibration.json")
        for strategy, grid in diag["grids"].items():
            calibrations.extend({**name, "strategy": strategy, **item} for item in grid["candidates"])
    return pd.DataFrame(folds), pd.DataFrame(wells), pd.DataFrame(calibrations), pd.DataFrame(slices), grouped, raw


def aggregate(groups, folds, wells, cfg):
    out = []
    for (window, model, mode, strategy), dirs in sorted(groups.items()):
        f = folds.query("window == @window and model == @model and mode == @mode and strategy == @strategy")
        w = wells.query("window == @window and model == @model and mode == @mode and strategy == @strategy")
        true_counts = w[["tn", "fp", "fn", "tp"]].sum()
        tn, fp, fn, tp = map(int, true_counts)
        nt = len(w)
        if nt != len(w["well"].unique()) or nt != 40:
            raise ValueError("An aggregate must contain each of the 40 wells exactly once")
        traces = [pd.read_parquet(path / f"{strategy}-predictions.parquet", columns=["score", "label"]) for path in dirs]
        trace = pd.concat(traces, ignore_index=True)
        rank = binary_metrics(trace["label"].to_numpy(), trace["score"].to_numpy(), 0)
        recalls = (safe_ratio(tp, tp + fn), safe_ratio(tn, tn + fp))
        events = [r for path in dirs for r in read_json(path / f"{strategy}-events.json")]
        delay = [r["strict_delay"] for r in events if r["strict_delay"] is not None]
        durations = [s for r in events for s in r["durations"]]
        score = w["strict_rate"].dropna().to_numpy()
        interval = bootstrap(score, cfg["seed"], cfg["bootstrap_repetitions"])
        ap = bootstrap(w["average_precision"], cfg["seed"], cfg["bootstrap_repetitions"])
        max_hits = int(w["strict"].max())
        record = {
            "window": window, "model": model, "mode": mode, "strategy": strategy, "wells": nt,
            "average_precision": rank["average_precision"], "macro_ap": ap["mean"], "macro_ap_n": ap["n"],
            "macro_ap_low": ap["low"], "macro_ap_high": ap["high"],
            "median_ap": w["average_precision"].median(), "min_ap": w["average_precision"].min(),
            "max_ap": w["average_precision"].max(),
            "pr_auc": rank["pr_auc"], "roc_auc": rank["roc_auc"], "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "precision": safe_ratio(tp, tp + fp), "recall": recalls[0],
            "f1": safe_ratio(2 * tp, 2 * tp + fp + fn),
            "balanced_accuracy": np.mean(recalls) if all(r is not None for r in recalls) else None,
            "prevalence": safe_ratio(tp + fn, tp + fn + fp + tn),
            "strict": int(f["strict"].sum()), "events": int(f["events"].sum()),
            "missed": int(f["missed"].sum()), "overlap": int(f["overlap"].sum()),
            "event_recall_micro": safe_ratio(f["strict"].sum(), f["events"].sum()),
            "event_overlap_micro": safe_ratio(f["overlap"].sum(), f["events"].sum()),
            "carried": int(f["carried"].sum()),
            "scorable_events": int(f["scorable_events"].sum()),
            "macro": interval["mean"], "macro_wells": interval["n"], "macro_low": interval["low"],
            "macro_high": interval["high"], "median_well": float(np.median(score)) if len(score) else None,
            "min_well": float(score.min()) if len(score) else None, "max_well": float(score.max()) if len(score) else None,
            "zero_wells": int((score == 0).sum()), "largest_well_hits": max_hits,
            "normal_triggers": int(f["normal_triggers"].sum()), "normal_seconds": int(f["normal_seconds"].sum()),
            "false_per_hour": safe_ratio(f["normal_triggers"].sum() * 3600, f["normal_seconds"].sum()),
            "occupancy": safe_ratio(sum(r["normal_alarm_windows"] for r in events), tn + fp),
            "normal_alarm_seconds": int(f["normal_alarm_seconds"].sum()),
            "normal_time_alarm_share": safe_ratio(f["normal_alarm_seconds"].sum(), f["normal_seconds"].sum()),
            "unknown_alarm_seconds": int(f["unknown_alarm_seconds"].sum()),
            "unknown_seconds": int(f["unknown_seconds"].sum()),
            "unscorable_seconds": int(f["unscorable_seconds"].sum()),
            "fully_active_files": int(f["fully_active_files"].sum()), "files": int(f["files"].sum()),
            "fully_active_file_share": safe_ratio(f["fully_active_files"].sum(), f["files"].sum()),
            "merged_episodes": int(f["merged_episodes"].sum()), "events_with_delay": len(delay),
            "delay_p50": float(np.median(delay)) if delay else None,
            "delay_p90": float(np.quantile(delay, .9)) if delay else None,
            "episode_duration_p50": float(np.median(durations)) if durations else None,
            "score_coverage": safe_ratio(sum(r["positive_above"] for r in events), tp + fn),
            "folds_meet_primary_burden": int(((f["false_per_hour"] <= cfg["primary_new_alarm_cap"]) &
                                              (f["occupancy"] <= cfg["primary_occupancy_cap"])).sum()),
        }
        out.append(record)
    return pd.DataFrame(out)


def paired(wells, cfg):
    comparisons = []
    for model in wells["model"].unique():
        w = wells.query("window == 300 and mode == 'M0' and model == @model")
        table = w.pivot(index="well", columns="strategy", values="strict_rate")
        for strategy in ("T1", "T2", "T3"):
            delta = (table[strategy] - table["T0"]).dropna()
            interval = bootstrap(delta, cfg["seed"], cfg["bootstrap_repetitions"])
            comparisons.append({"model": model, "strategy": strategy, **interval,
                                "better_wells": int((delta > 0).sum()), "worse_wells": int((delta < 0).sum())})
    return pd.DataFrame(comparisons)


def slice_metrics(labels, scores, threshold):
    if np.any(labels >= 0):
        return binary_metrics(labels, scores, threshold)
    counts = ("labeled_windows", "positive_windows", "negative_windows",
              "predicted_positive_windows", "tn", "fp", "fn", "tp")
    rates = ("precision", "recall", "f1", "balanced_accuracy", "accuracy",
             "false_positive_rate", "false_negative_rate", "pr_auc", "average_precision", "roc_auc")
    return {**dict.fromkeys(counts, 0), **dict.fromkeys(rates), "unlabeled_windows": len(labels)}


def stratified_ablation(groups, reports):
    well_slices, event_slices = [], []
    for (window, model, mode, strategy), paths in sorted(groups.items()):
        if window != 300 or strategy != "T0" or model not in {"robust_z", "random_forest"}:
            continue
        for path in paths:
            threshold = read_json(path / "calibration.json")["policies"]["T0"]["threshold"]
            trace = pd.read_parquet(path / "T0-predictions.parquet")
            label = {"model": model, "mode": mode, "fold": int(path.name.split("-")[0][4:])}
            for well, frame in trace.groupby("well"):
                for name, mask in (("at_most_25", frame["missing"].le(.25)), ("above_25", frame["missing"].gt(.25))):
                    p = frame[mask]
                    v = slice_metrics(p["label"].to_numpy(), p["score"].to_numpy(), threshold)
                    prevalence = safe_ratio(v["positive_windows"], v["labeled_windows"])
                    ap = v["average_precision"]
                    well_slices.append({**label, "well": well, "slice": name, **v, "prevalence": prevalence,
                          "ap_lift": ap - prevalence if ap is not None and prevalence is not None else None,
                          "occupancy": safe_ratio(int((p["alarm"] & p["label"].eq(0)).sum()), v["negative_windows"])})
            event_missing = trace[trace["label"].eq(1)].groupby("instance")["missing"].mean()
            for event in read_json(path / "T0-events.json"):
                if not event["event_labeled"]:
                    continue
                fraction = event_missing.get(event["instance"], np.nan)
                level = "unscorable" if pd.isna(fraction) else ("above_25" if fraction > .25 else "at_most_25")
                event_slices.append({**label, "well": event["well"], "instance": event["instance"],
                                     "slice": level, "missing_fraction": fraction,
                                     "strict": event["strict"], "overlap": event["overlap"]})
    events = pd.DataFrame(event_slices)
    events.to_csv(reports / "event-missingness-slices.csv", index=False)
    pd.DataFrame(well_slices).to_csv(reports / "well-missingness-slices.csv", index=False)
    return events.groupby(["model", "mode", "slice"], as_index=False).agg(
        events=("instance", "size"), strict=("strict", "sum"), overlap=("overlap", "sum"))


def table(rows, columns):
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows[columns].itertuples(index=False, name=None):
        cells = [fmt(v) if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def figures(output, well, folds, agg, grids, profiles, shifts, paired_wells):
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": .2, "font.size": 9})

    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(output / filename, dpi=145)
        plt.close(fig)

    primary = well.query("window == 300 and model == 'robust_z' and mode == 'M0' and strategy == 'T0'")
    fig, axs = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for ax, key, text in zip(axs, ("strict_rate", "average_precision"),
                             ("Strict event detection", "Average precision")):
        x = np.arange(len(primary))
        ax.scatter(x, primary[key], s=21, color="#1c576e")
        ax.scatter(x[pd.isna(primary[key])], np.full(pd.isna(primary[key]).sum(), -.06),
                   marker="x", color="#9b5437", label="Undefined")
        ax.set_title(text)
        ax.set_ylim(-.1, 1.05)
        if key == "strict_rate":
            for i, row in enumerate(primary.itertuples()):
                if row.events:
                    ax.text(i, row.strict_rate + .035, f"{row.strict}/{row.events}", fontsize=5,
                            ha="center", rotation=30)
        ax.legend(loc="upper right")
    axs[-1].set_xticks(np.arange(len(primary)), [s.split("-")[1] for s in primary["well"]], rotation=90)
    axs[-1].set_xlabel("Held-out anonymized well ID")
    save(fig, "well-detection-ap.png")

    heat = profiles.pivot(index="well", columns="sensor", values="missing")
    fig, ax = plt.subplots(figsize=(11, 9))
    img = ax.imshow(heat, aspect="auto", vmin=0, vmax=1, cmap="YlGnBu")
    ax.set_xticks(range(len(heat.columns)), heat.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(heat.index)), heat.index, fontsize=6)
    ax.set_title("Raw missing fraction by well and sensor (all real files)")
    fig.colorbar(img, ax=ax)
    save(fig, "sensor-missingness.png")

    four = ["WELL-00010", "WELL-00001", "WELL-00024", "WELL-00020"]
    fig, axs = plt.subplots(2, 2, figsize=(10, 6))
    for ax, sensor in zip(axs.flat, ("P-TPT", "T-TPT", "P-PDG", "T-PDG")):
        sub = shifts.query("sensor == @sensor and phase == 'normal'").set_index("well").reindex(four)
        for i, row in enumerate(sub.itertuples()):
            for label, color, offset in (("train", "#2f6581", -.13), ("test", "#bb6938", .13)):
                med = getattr(row, f"{label}_median")
                lo, hi = getattr(row, f"{label}_p10"), getattr(row, f"{label}_p90")
                scale = 1e6 if sensor.startswith("P-") else 1
                if pd.notna(med):
                    ax.errorbar(i + offset, med / scale, yerr=[[(med-lo)/scale], [(hi-med)/scale]],
                                fmt="o", color=color, label=label if i == 0 else None)
        ax.set_xticks(range(len(four)), [x[-5:] for x in four])
        ax.set_title(sensor + (" (MPa)" if sensor.startswith("P-") else " (°C)"))
        ax.legend(loc="best")
    fig.suptitle("Normal phase medians and 10th–90th percentiles, training vs held-out wells")
    save(fig, "train-test-distributions.png")

    ab = agg.query("window == 300 and strategy == 'T0' and model in ['robust_z', 'random_forest']")
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    for ax, key, title in zip(axs, ("macro_ap", "macro"), ("Mean well AP", "Mean well strict event detection")):
        ab.pivot(index="mode", columns="model", values=key).plot.bar(ax=ax, rot=0, color=["#285a74", "#bc783f"])
        ax.set_title(title)
        ax.set_ylim(0, 1)
    save(fig, "missingness-ablation.png")

    gg = grids.query("window == 300 and model == 'robust_z' and mode == 'M0'")
    fig, ax = plt.subplots(figsize=(7, 5))
    for policy, g in gg.groupby("strategy"):
        ax.scatter(g["fah"], g["macro"], c=g["occupancy"], vmin=0, vmax=.3, cmap="viridis",
                   label=policy, alpha=.7, marker="o" if policy == "T1" else "s")
    ax.axvline(.3, color="#964b41", linestyle="--")
    ax.set(xlabel="Validation normal triggers per hour", ylabel="Validation mean well strict detection",
           title="Inner OOF candidate trade-offs (color: normal-window occupancy)")
    ax.legend()
    fig.colorbar(ax.collections[0], ax=ax, label="Normal occupancy")
    save(fig, "threshold-tradeoff.png")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    diff = paired_wells.sort_values("well").query("model == 'robust_z'")
    for ax, strat in zip(axs, ("T1", "T3")):
        pts = diff.loc[diff["strategy"].eq(strat)].dropna(subset=["delta"])
        ax.bar(range(len(pts)), pts["delta"], color="#2a5e76")
        ax.set_xticks(range(len(pts)), pts["well"].str[-5:], rotation=90, fontsize=6)
        ax.set_title(f"Robust Z {strat} minus T0")
        ax.set_ylabel("Strict detection proportion difference")
    save(fig, "paired-well-differences.png")

    fig, ax = plt.subplots(figsize=(9, 4))
    ff = folds.query("window == 300 and mode == 'M0' and strategy == 'T0'")
    ff["strict_rate"].groupby([ff["fold"], ff["model"]]).first().unstack().plot.bar(ax=ax, rot=0)
    ax.set(xlabel="Outer fold (10 wells each)", ylabel="File-event strict detection rate")
    save(fig, "outer-fold-performance.png")


def cases(project, raw, reports, run, cfg, traces=None):
    detail = pd.read_csv(reports / "alarm-audit.csv")
    scored = pd.read_parquet(traces or project / "results/v0.2.0/alarm-traces.parquet")
    _, phase_map, _ = read_config(raw)
    out = []
    carried = detail.loc[detail["primary_reason"].eq("C")].iloc[0]
    for well, succeeded, carried_case in (("WELL-00010", True, False), ("WELL-00001", False, False),
                            ("WELL-00024", False, False), ("WELL-00020", True, False),
                            (carried["well"], False, True)):
        matches = detail[(detail["well"] == well) & (detail["strict"] == succeeded)]
        if well == "WELL-00001" and (matches["primary_reason"] == "C").any():
            matches = matches[matches["primary_reason"] == "C"]
        item = carried if carried_case else matches.iloc[0]
        path = item["instance"]
        start = pd.Timestamp(item["onset"])
        upper = max(start + pd.Timedelta(minutes=20), pd.Timestamp(item["first_positive_alarm"]) + pd.Timedelta(minutes=5)
                    if pd.notna(item["first_positive_alarm"]) else start)
        right = min(upper, start + pd.Timedelta(hours=2))
        left = start - pd.Timedelta(minutes=20)
        raw_frame = pq.read_table(raw / path, columns=["timestamp", "class", "P-TPT", "T-TPT", "P-PDG",
                                                       "P-ANULAR", "T-PDG"]).to_pandas(ignore_metadata=True)
        raw_frame = raw_frame[raw_frame["timestamp"].between(left, right)]
        part = scored[(scored["instance"] == path) & scored["timestamp"].between(left, right)]
        available = [c for c in raw_frame if c not in {"timestamp", "class"} and raw_frame[c].count()]
        sensor = available[0] if available else None
        fig, axs = plt.subplots(4, 1, figsize=(9, 7), sharex=True)
        if sensor:
            scale = 1e6 if sensor.startswith("P-") else 1
            axs[0].plot(raw_frame["timestamp"], raw_frame[sensor] / scale, color="#285a74")
            axs[0].set_ylabel(f"{sensor} ({'MPa' if scale > 1 else '°C'})")
        axs[1].plot(part["timestamp"], part["score"], label="Frozen v0.1.0 score")
        axs[1].axhline(item["threshold"], color="#9c5737", linestyle="--", label="Frozen threshold")
        axs[1].scatter(part.loc[part["alarm"], "timestamp"], part.loc[part["alarm"], "score"], s=6,
                       color="#9c5737", label="Alarm active")
        axs[1].legend(loc="best", fontsize=7)
        labels = raw_frame["class"].map(phase_map).map({"normal": 0, "transient": 1, "anomaly": 2}).fillna(-1)
        axs[2].step(raw_frame["timestamp"], labels, where="post")
        axs[2].set_yticks([-1, 0, 1, 2], ["Unknown", "Normal", "Transient", "Anomaly"])
        for folder in run.glob("fold*-300-robust_z-M0"):
            found = pd.read_parquet(folder / "T0-predictions.parquet", filters=[("instance", "=", path)])
            if found.empty:
                continue
            policies = read_json(folder / "calibration.json")["policies"]
            t = found[found["timestamp"].between(left, right)]
            axs[3].plot(t["timestamp"], t["score"], label="Outer-held-out percentile")
            for policy, color, style in (("T0", "#6a7581", "--"), ("T1", "#a35935", "--"),
                                         ("T3", "#817446", ":")):
                axs[3].axhline(policies[policy]["threshold"], color=color, linestyle=style, label=policy)
            break
        axs[3].legend(loc="best", ncol=2, fontsize=7)
        axs[3].set_ylabel("Normal percentile")
        for ax in axs:
            ax.axvline(start, color="#555555", linestyle=":")
        fig.suptitle(f"{well} | event {item['event']} | historical research")
        fig.autofmt_xdate()
        fig.tight_layout()
        name = f"case-carried-{well}.png" if carried_case else f"case-{well}.png"
        fig.savefig(reports / "figures" / name, dpi=145)
        plt.close(fig)
        out.append(f"- [{well}](figures/{name})，事件 {item['event']}，"
                   + ("原严格命中。" if succeeded else f"原漏检主因 {item['primary_reason']}。"))
    return out


def build(project, raw, reports, run, cache, plan, audit, rows, cfg, baseline=BASELINE, traces=None):
    folds, wells, grids, slices, groups, raw_metrics = collect(run, cfg)
    overall = aggregate(groups, folds, wells, cfg)
    deltas = paired(wells, cfg)
    protocol = read_json(run / "run.json")
    for name, frame in (("outer-fold-metrics", folds), ("well-metrics", wells),
                        ("alarm-calibration-grid", grids), ("test-missingness-slices", slices),
                        ("summary", overall), ("paired-wells", deltas)):
        frame.to_csv(reports / f"{name}.csv", index=False)
    well_main = wells.query("window == 300 and model == 'robust_z' and mode == 'M0' and strategy == 'T0'")
    trace = pd.concat([pd.read_parquet(f / "T0-predictions.parquet")
                       for f in groups[(300, "robust_z", "M0", "T0")]], ignore_index=True)
    phases = read_json(cache / "phase-runs.json")
    physical_time(rows, phases, trace, cfg["step"]).to_csv(reports / "crosswell-physical-time.csv", index=False)
    scores = trace.groupby(["well", "label"])[["raw_score", "score"]].quantile([.1, .5, .9])
    scores.to_csv(reports / "well-score-quantiles.csv")
    overlap_report(project, reports, rows, phases, baseline)
    profile, distances = distribution(cache, plan, audit, rows, reports, well_main)
    w = wells.query("window == 300 and mode == 'M0'").pivot(
        index=["well", "model"], columns="strategy", values="strict_rate")
    paired_wells = w.drop(columns="T0").subtract(w["T0"], axis=0).stack(future_stack=True).rename("delta").reset_index()
    figures(reports / "figures", wells, folds, overall, grids, profile, distances, paired_wells)
    case_links = cases(project, raw, reports, run, cfg, traces)
    active = overall.query("window == 300 and mode == 'M0'")
    baseline = active[(active["model"] == "robust_z") & (active["strategy"] == "T0")].iloc[0]
    dummy = active[(active["model"] == "dummy") & (active["strategy"] == "T0")].iloc[0]
    ablation = overall.query("window == 300 and strategy == 'T0' and model in ['robust_z', 'random_forest']").copy()
    ablation["AP_minus_prevalence"] = ablation["average_precision"] - ablation["prevalence"]
    ab_cols = ["model", "mode", "average_precision", "prevalence", "AP_minus_prevalence",
               "macro_ap", "strict", "events", "macro", "occupancy", "false_per_hour"]
    ab_summary = table(ablation, ab_cols)
    event_slices = stratified_ablation(groups, reports)
    count_300 = slices.query("window == 300 and strategy == 'T0' and model == 'robust_z' and mode == 'M0'")
    slice_story = []
    for label, group in count_300.groupby("slice"):
        n = group["labeled_windows"].sum()
        prev = group["positive_windows"].sum() / n
        lift = (group["average_precision"] - group["prevalence"]).mean()
        slice_story.append(f"- {label}，{n:,} 个窗口，正类 {prev:.1%}，折平均 AP 减正类比例 {lift:.3f}。")
    (reports / "missingness-ablation.md").write_text(
        "# 缺失模式消融\n\nRobust Z 和 Random Forest 共用四个测试折、300 秒窗口、30 秒步长和 T0。"
        "每折用当折训练井选择相应测点，测试缺失分层使用该折 M0 测点。"
        "M1 仍可能通过填补特征间接获得缺失模式。M2 的 AP 说明缺失信息可预测标签，"
        "也可能反映采集配置、井和事件构成的关联。\n\n" + ab_summary + "\n\n" +
        "\n".join(slice_story) + "\n\n事件缺失分层按同一个文件的阳性窗平均缺失率定义。"
        "该分层只用于测试后诊断，无阳性可评分窗的事件单列。\n\n" +
        table(event_slices, ["model", "mode", "slice", "events", "strict", "overlap"]) +
        "\n\n[按折缺失分层与 Precision、Recall](test-missingness-slices.csv)"
        " · [分缺失级别的井指标](well-missingness-slices.csv)"
        " · [逐井指标](well-metrics.csv) · [消融图](figures/missingness-ablation.png)\n", encoding="utf-8")
    policy_columns = ["model", "strategy", "strict", "events", "overlap", "macro", "zero_wells",
                      "false_per_hour", "occupancy", "normal_alarm_seconds", "delay_p50", "delay_p90",
                      "folds_meet_primary_burden"]
    compare = table(active, policy_columns)
    chosen = active.query("model == 'robust_z' and strategy == 'T1'").iloc[0]
    hys = active.query("model == 'robust_z' and strategy == 'T3'").iloc[0]
    overfit = folds.query("window == 300 and mode == 'M0' and strategy in ['T1','T3']")
    feasible = overfit.groupby(["model", "strategy"])["calibration_feasible"].apply(lambda x: int(x.eq(True).sum()))
    calib_lines = [f"- {model} / {strategy}，内层满足主约束 {n}/{cfg['outer_folds']} 折。"
                   for (model, strategy), n in feasible.items()]
    (reports / "threshold-calibration.md").write_text(
        "# 报警策略校准\n\nT0 使用折外窗口 F1 与原连续触发评分。T1 在预冻结预算下优先提升等权井严格检出。"
        "T2 使用正常训练评分的右侧经验百分位。T3 同时使用滞回，低阈和两个确认窗才解除。"
        "逐折校准文件保留原始训练分数的五个分位数、最终重拟合尺度、已冻结阈值，以及不同预算的候选。"
        "经验百分位依赖训练正常样本，尾端并列与折外分布偏移仍会影响阈值迁移。\n\n"
        "预冻结主约束为每正常小时 0.3 次和 10% 正常窗占用，"
        "两者均须满足。无可行候选时记录约束超额最少的诊断配置。"
        "图表中的测试合规折数和内层可行折数各自独立。\n\n" + "\n".join(calib_lines) +
        "\n\n" + compare + "\n\n" + table(deltas, ["model", "strategy", "n", "mean", "low", "high",
                                                         "better_wells", "worse_wells"]) +
        "\n\n[内层权衡图](figures/threshold-tradeoff.png) · [内层候选明细](alarm-calibration-grid.csv)"
        " · [逐折内外层指标](outer-fold-metrics.csv) · [配对井差异](paired-wells.csv)\n", encoding="utf-8")
    baseline_audit = read_json(reports / "alarm-audit-summary.json")
    fit = sum(rec["seconds_fit"] for rec in raw_metrics)
    wall = sum(rec["wall_seconds"] for rec in raw_metrics)
    peaks = [r["process_peak_rss_bytes"] for r in raw_metrics if r["process_peak_rss_bytes"]]
    readings = [r["process_rss_bytes"] for r in raw_metrics if r["process_rss_bytes"]]
    peak = max(peaks or readings, default=None)
    memory = f"{peak / 2**30:.2f} GiB" if peak is not None else "未采集"
    disk = sum(f.stat().st_size for f in run.rglob("*") if f.is_file())
    cache_bytes = sum(f.stat().st_size for f in cache.glob("*") if f.is_file())
    main_columns = ["window", "model", "average_precision", "pr_auc", "roc_auc", "f1", "prevalence",
                    "strict", "events", "overlap", "macro", "macro_wells", "macro_low", "macro_high",
                    "false_per_hour", "occupancy"]
    intro = f"""# 基于 Petrobras 3W 的海上油井异常检测跨井泛化与报警校准

## 原实验与报警审计

原 18 个配置共享一个固定测试集。复用存档预测重算，300 秒 Robust Z 的严格命中 {baseline_audit['strict']}/{baseline_audit['events']}，等权井召回 {baseline_audit['macro']:.2%}。重叠口径为 {baseline_audit['overlap']}/{baseline_audit['events']}。原 69 个漏检包含始终未达到阈值 44、前序报警延续 24、连续确认不足 1。重叠事件口径变化使观测覆盖更清楚，模型分数保持相同。一直报警的 Dummy 在原记录中 85,977 个正常窗口全部报警，新触发却为零。 [逐事件报警审计](alarm-audit.md)

## 方法

40 口井各做一次外层测试。四个外折各 10 井，内部三折依次保留验证井。测点筛选、填补、模型和训练正常分数参考均按当前训练井拟合。固定模型参数后，阈值和告警确认由内层折外评分锁定，随后重拟合外层训练井。验证与最终评分均以训练正常评分作经验百分位校准。正目标为标注过渡或稳态异常，未知标签只参与时间轴。 [划分清单](../../experiments/v0.2.0/folds.json) · [预冻结协议](../../experiments/v0.2.0/PROTOCOL.md)

每个配置的微平均 AP 按合并折外百分位评分计算，分类混淆矩阵使用各外折已经锁定的阈值。不同模型的评分范围和尾部分辨率可能不同。井级指标只在分母有效时纳入等权平均。工作点对照使用共同分折与共同评价口径。

## 跨井结果

{table(overall.query("strategy == 'T0' and mode == 'M0'"), main_columns)}

300 秒 Robust Z M0/T0 在 {int(baseline['macro_wells'])} 个有异常事件的测试井中，等权严格召回 {baseline['macro']:.1%}，95% 井级重采样区间 {baseline['macro_low']:.1%}–{baseline['macro_high']:.1%}。零命中井 {int(baseline['zero_wells'])} 口，单井最多贡献 {int(baseline['largest_well_hits'])}/{int(baseline['strict'])} 个命中。Dummy 折外正常报警占用为 {dummy['occupancy']:.1%}。 [逐井事件与 AP](figures/well-detection-ap.png) · [各折差异](figures/outer-fold-performance.png)

## 缺失模式、阈值与数据偏移

- **RQ6**　原测试存在分数未超阈和触发定义两类失效。分数覆盖、严格新触发和报警重叠共同说明问题。
- **RQ7**　40 井的折外结果中存在零命中井，单一集合的事件微平均会放大多事件井的作用。
- **RQ8**　仅用缺失率的 M2 提供数据采集模式的可预测性对照。两模型的差值和缺失正类比例见消融结果。 [缺失模式消融](missingness-ablation.md)
- **RQ9**　真实井的测点、工况和分布存在差异。按正常、过渡、稳态阶段比较主要压力与温度，距离与逐井性能关系属于描述关联。 [分布偏移](distribution-shift.md)
- **RQ10**　同一 Robust Z 评分下，T0、T1、T3 等权严格召回依次为 {baseline['macro']:.1%}、{chosen['macro']:.1%}、{hys['macro']:.1%}，对应正常窗占用为 {baseline['occupancy']:.1%}、{chosen['occupancy']:.1%}、{hys['occupancy']:.1%}。在外层同时满足两个预算的折数依次为 {int(baseline['folds_meet_primary_burden'])}、{int(chosen['folds_meet_primary_burden'])}、{int(hys['folds_meet_primary_burden'])}。该对照直接衡量报警工作点，逐窗评分的 AP 保持固定。 [阈值校准](threshold-calibration.md)

同井文件重叠的数值一致性通过原始逐秒测量核实。物理时间去重作为时长敏感性，事件仍按文件定义。 [重叠分析](overlap-analysis.md) · [跨井物理秒统计](crosswell-physical-time.csv)

## 典型案例

{chr(10).join(case_links)}

## 不确定性与限制

宏平均区间以井为单元，固定随机种子 42 重采样 4,000 次，配对差值在两策略均可定义的井上计算。外层模型共享部分训练井，区间只描述本数据中井间变异。历史插值、同井重复秒、类别和事件长度不平衡限制外推。由于 v0.1.0 的固定测试已被查看，本研究是同一公开数据集的回顾性验证。可用异常标签不覆盖所有物理过程，提前存在的报警仅计覆盖。未评估目标井在线适应、模拟增强或实际生产部署。

## 数据与代码复现

固定上游提交为 {audit['upstream_commit']}。运行 {run.name} 复用既有 10 个测点的窗口特征，并扩展其他 17 个测点后逐折训练。共 {len(raw_metrics)} 个折与模型配置，{len(folds)} 个折外策略结果。拟合及训练分数参考计算累计 {fit:.1f} 秒，配置总计 {wall:.1f} 秒，进程工作集 {memory}，运行制品 {disk / 2**20:.1f} MiB，特征缓存 {cache_bytes / 2**20:.1f} MiB。资源统计不含已存在的数据集和原实验制品。 [复现步骤](../../PROGRESS.md) · [Petrobras 3W 数据论文](https://doi.org/10.1038/s41597-026-07225-z)
"""
    (reports / "research-report.md").write_text(intro, encoding="utf-8")
    write_json(reports / "run-summary.json", {"run": run.name, "run_git": protocol["git"],
               "fit_seconds": fit, "configuration_wall_seconds": wall, "process_peak_bytes": peak,
               "result_bytes": disk, "feature_cache_bytes": cache_bytes, "configuration_count": len(raw_metrics),
               "outer_evaluations": len(folds), "summary": json.loads(overall.to_json(orient="records"))})
    print(reports / "research-report.md")
