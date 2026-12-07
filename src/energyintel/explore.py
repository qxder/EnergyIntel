"""Generate research figures from an audited set of Petrobras files."""

import json
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from energyintel.data import invalid_sensor, read_config


PHASE_COLORS = {"normal": "#cddfeb", "transient": "#efbf72",
                "anomaly": "#cf6b55", "unlabeled": "#e7e7e7", "unknown": "#b2a9be"}


def save(fig, output, name):
    fig.tight_layout()
    fig.savefig(output / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def unit(definition):
    match = re.search(r"\[([^\[\]]+)\]$", definition)
    return match[1] if match else "unknown unit"


def frame_for(root, instance, sensors, stride=1):
    table = pq.read_table(root / instance["path"], columns=["timestamp", "class", *sensors])
    frame = table.to_pandas(ignore_metadata=True)
    return frame.iloc[::stride]


def distributions(report, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    data = pd.DataFrame(report["instances"])
    counts = pd.crosstab(data["event"], data["source"])
    counts.plot.bar(stacked=True, ax=axes[0, 0], color=["#9690b3", "#3d6888", "#d4a862"][:counts.shape[1]])
    axes[0, 0].set(xlabel="Instance event code", ylabel="Files", title="Event representation")
    by_well = {well: item["rows"] for well, item in report["by_well"].items()}
    pd.Series(by_well).sort_values(ascending=False).plot.bar(ax=axes[0, 1], color="#3d6888")
    axes[0, 1].set(xlabel="Anonymized real well", ylabel="Observations", title="Well coverage")
    phase_names = list(PHASE_COLORS)
    counts = pd.DataFrame({name: group["phase_shares"] for name, group in report["by_source"].items()})
    counts.reindex(phase_names).T.plot.bar(stacked=True, ax=axes[1, 0],
                                          color=[PHASE_COLORS[p] for p in phase_names])
    axes[1, 0].set(xlabel="Source", ylabel="Fraction of observations", title="Phase imbalance")
    by_source = {source: {sensor: stats["missing_share"] for sensor, stats in group["sensors"].items()}
                 for source, group in report["by_source"].items()}
    missing = pd.DataFrame(by_source).T
    mesh = axes[1, 1].imshow(missing, aspect="auto", vmin=0, vmax=1, cmap="Blues")
    axes[1, 1].set_xticks(range(len(missing.columns)), missing.columns, rotation=90, fontsize=6)
    axes[1, 1].set_yticks(range(len(missing.index)), missing.index)
    axes[1, 1].set_title("Missing fraction by source and sensor")
    fig.colorbar(mesh, ax=axes[1, 1], fraction=0.04)
    fig.suptitle(f"3W instance and observation coverage ({report['scope']} scope)")
    save(fig, output, "coverage.png")


def real_sensor_figures(root, report, real, definitions, output):
    usable = [name for name, stats in report["by_source"]["real"]["sensors"].items()
              if stats["finite"] and name.startswith(("P-", "T-", "Q"))]
    if not usable:
        return
    usable = sorted(usable, key=lambda name: (
        not name.startswith(("P-TPT", "T-TPT", "QGL", "P-PDG")),
        report["by_source"]["real"]["sensors"][name]["missing_share"],
    ))[:6]
    frames = []
    for instance in real:
        stride = max(1, (instance["rows"] + 499) // 500)
        frame = frame_for(root, instance, usable, stride)
        clean = frame[usable].astype("float64").replace([np.inf, -np.inf], np.nan)
        for name in usable:
            clean[name] = clean[name].mask(invalid_sensor(name, clean[name].to_numpy()))
        frames.append(clean.assign(well=instance["well"]))
    readings = pd.concat(frames, ignore_index=True)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for axis, name in zip(axes.flat, usable):
        groups = [(well, series.dropna()) for well, series in readings.groupby("well")[name]]
        groups = [(well, series) for well, series in groups if len(series)]
        axis.boxplot([series for _, series in groups], tick_labels=[well for well, _ in groups],
                     showfliers=False)
        axis.tick_params(axis="x", rotation=90, labelsize=6)
        axis.set_title(name)
        axis.set_ylabel(unit(definitions[name]))
    for axis in list(axes.flat)[len(usable):]:
        axis.axis("off")
    fig.suptitle("Observed sensor distributions by real well (systematic subsample)")
    save(fig, output, "real-well-distributions.png")
    correlations = readings[usable].corr(min_periods=30)
    fig, axis = plt.subplots(figsize=(6, 5))
    mesh = axis.imshow(correlations, vmin=-1, vmax=1, cmap="RdBu_r")
    axis.set_xticks(range(len(usable)), usable, rotation=45, ha="right")
    axis.set_yticks(range(len(usable)), usable)
    axis.set_title("Pearson correlation, overlapping finite real readings")
    fig.colorbar(mesh, ax=axis, label="Pearson r")
    save(fig, output, "real-correlation.png")


def plot_case(root, instance, definitions, phases, output):
    present = [name for name, stat in instance["sensors"].items()
               if stat["finite"] and not stat["constant"] and name.startswith(("P-", "T-", "Q"))]
    sensors = sorted(present, key=lambda name: (
        not name.startswith(("P-TPT", "T-TPT", "QGL", "P-PDG")),
        -instance["sensors"][name]["finite"],
    ))[:4]
    if not sensors:
        return
    frame = frame_for(root, instance, sensors).sort_values("timestamp")
    frame["phase"] = frame["class"].map(phases).where(
        lambda values: values.notna(), np.where(frame["class"].isna(), "unlabeled", "unknown"))
    change = frame["phase"].ne(frame["phase"].shift())
    runs = frame.loc[change, ["timestamp", "phase"]].reset_index(drop=True)
    ends = list(runs["timestamp"].iloc[1:]) + [frame["timestamp"].iloc[-1]]
    fig, axes = plt.subplots(len(sensors), 1, sharex=True, squeeze=False,
                             figsize=(10, 1.85 * len(sensors) + 1))
    used = set()
    for axis, sensor in zip(axes.flat, sensors):
        for (_, row), end in zip(runs.iterrows(), ends):
            phase = row["phase"]
            axis.axvspan(row["timestamp"], end, color=PHASE_COLORS[phase], alpha=0.58,
                         label=phase if phase not in used else None)
            used.add(phase)
        axis.plot(frame["timestamp"], frame[sensor], color="#203c52", linewidth=0.85)
        axis.set_ylabel(f"{sensor}\n[{unit(definitions[sensor])}]")
    axes[0, 0].legend(loc="upper right", ncol=4)
    axes[-1, 0].set_xlabel("Timestamp recorded by Petrobras")
    fig.suptitle(f"{instance['well']}  |  event {instance['event']}  |  source real")
    save(fig, output, f"real-event-{instance['event']}-{Path(instance['path']).stem}.png")


def explore(root, audit_path, output):
    report = json.loads(audit_path.read_text(encoding="utf-8"))
    _, phases, definitions = read_config(root)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.18, "font.size": 9})
    distributions(report, output)
    real = [i for i in report["instances"] if i["source"] == "real"]
    if not real:
        return
    real_sensor_figures(root, report, real, definitions, output)
    selected = {}
    ordered = sorted(real, key=lambda row: (-len(row["phases"]), row["path"]))
    for instance in ordered:
        selected.setdefault(instance["event"], instance)
        if len(selected) == 3:
            break
    for instance in selected.values():
        plot_case(root, instance, definitions, phases, output)
