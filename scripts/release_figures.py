"""Render standalone PNG/SVG release figures from verified research artifacts."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GRAY = "#214b69", "#c26938", "#596a75"


def generate(root, output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "figure.facecolor": "white",
                         "axes.grid": True, "grid.alpha": .18, "svg.fonttype": "none",
                         "svg.hashsalt": "energyintel-release"})
    reports = root / "reports"
    study = reports / "v0.2.0"
    rc = json.loads((reports / "rc-audit.json").read_bytes())
    summary = pd.read_csv(study / "summary.csv")
    baseline = pd.read_csv(reports / "sql/06_model_comparison.csv")
    well = pd.read_csv(study / "well-metrics.csv")
    audit = pd.read_csv(study / "alarm-audit.csv")
    chosen = rc["crosswell"]["selected"]

    def save(fig, name, note):
        fig.text(.055, .012, note, fontsize=8, color=GRAY)
        fig.tight_layout(rect=(0, .045, 1, 1))
        credit = "EnergyIntel. Adapted from Petrobras 3W Dataset 2.0.0, CC BY 4.0."
        fig.savefig(output / f"{name}.png", dpi=165, metadata={"Description": credit})
        svg = output / f"{name}.svg"
        fig.savefig(svg, metadata={"Description": credit, "Date": None})
        clean = "\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())
        svg.write_text(clean + "\n", encoding="utf-8", newline="\n")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.set_axis_off()
    for x, title, desc in ((.16, "Pinned Petrobras 3W", "Audit files and measurements"),
                           (.50, "Well-group evaluation", "Fit on training wells and tune in inner folds"),
                           (.84, "Alarm assessment", "Evaluate once per outer test well")):
        ax.text(x, .57, title, ha="center", va="center", color=BLUE, fontweight="bold",
                bbox={"boxstyle": "round,pad=.75", "fc": "#edf3f7", "ec": BLUE})
        ax.text(x, .25, desc, ha="center", va="center", color=GRAY, fontsize=9)
    for x in (.32, .66):
        ax.annotate("", xy=(x + .05, .57), xytext=(x - .05, .57),
                    arrowprops={"arrowstyle": "->", "color": BLUE})
    save(fig, "01-workflow", "Fixed baseline: 24/8/8 wells. Retrospective study: four outer folds and three inner folds.")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))
    source = rc["data"]["files"]
    names = ["real", "simulated", "drawn"]
    bars = axes[0].bar(names, [source[n] for n in names], color=[BLUE, GRAY, ORANGE])
    axes[0].bar_label(bars, labels=[f"{source[n]:,}" for n in names], padding=3)
    axes[0].set(ylim=(0, 1300), ylabel="Parquet files", title="Source composition")
    phases = rc["data"]["real_phases"]
    quality = {key.title(): phases[key] for key in ("normal", "transient", "anomaly", "unlabeled")}
    axes[1].barh(list(quality), np.asarray(list(quality.values())) / 1e6, color=[BLUE, GRAY, ORANGE, "#9caebc"])
    axes[1].set(xlabel="Observations (million)", title="Labels in real observations")
    save(fig, "02-dataset", "2,228 files and 76,587,318 observations in the pinned snapshot. Right: 32,872,250 real observations.")

    f = pd.read_csv(study / "well-sensor-profiles.csv")
    heat = f.pivot(index="well", columns="sensor", values="missing")
    fig, ax = plt.subplots(figsize=(10, 8))
    img = ax.imshow(heat, vmin=0, vmax=1, aspect="auto", cmap="Blues")
    ax.grid(False)
    ax.set_xticks(range(len(heat.columns)), heat.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(heat.index)), [s[-5:] for s in heat.index], fontsize=7)
    ax.set(ylabel="Anonymized well ID", title="Missing sensor readings by real well")
    fig.colorbar(img, ax=ax, label="Missing / recorded rows")
    save(fig, "03-missingness", "27 sensors, 40 wells and 32,872,250 real observations. Fractions use each sensor's per-well row count.")

    fig, ax = plt.subplots(figsize=(9, 4))
    base = baseline[baseline["length_seconds"].eq(300)].sort_values("average_precision")
    bars = ax.barh(base["model"].str.replace("_", " "), base["average_precision"],
                  color=[ORANGE if n == "robust_z" else BLUE for n in base["model"]])
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set(xlim=(0, 1.04), xlabel="Average precision", title="Fixed-split baselines at the 300-second window")
    save(fig, "04-fixed-baseline", "Same eight test wells and 231,481 labeled windows for all six models, of which 145,504 are positive.")

    selected = well.query("window == 300 and model == 'robust_z' and mode == 'M0' and strategy in ['T0','T1']")
    rates = selected.pivot(index="well", columns="strategy", values="strict_rate")
    counts = selected[selected["strategy"].eq("T0")].set_index("well")["events"]
    fig, ax = plt.subplots(figsize=(12, 4))
    x = np.arange(len(rates))
    ax.scatter(x - .14, rates["T0"], color=BLUE, s=20, label="T0")
    ax.scatter(x + .14, rates["T1"], color=ORANGE, s=20, label="T1")
    ax.scatter(x[rates["T0"].isna()], np.full(rates["T0"].isna().sum(), -.07), color=GRAY, marker="x",
               label="No labeled event")
    ax.set_xticks(x, [f"{n[-5:]} ({counts.loc[n]})" for n in rates.index], rotation=90, fontsize=7)
    ax.set(ylim=(-.12, 1.08), ylabel="Strict hits / file events", title="Held-out event detection varies by well")
    ax.legend()
    save(fig, "05-well-detection", "300 s Robust Z, identical M0 scores. Parentheses give event counts. 482 events in 33 wells.")

    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    cause = audit.loc[~audit.strict, "primary_reason"].value_counts()
    labels = ["Score never reached threshold", "Alarm carried into event", "Insufficient confirmation"]
    bars = ax.barh(labels[::-1], [cause[x] for x in ("B", "C", "A")], color=[GRAY, ORANGE, BLUE])
    ax.bar_label(bars, padding=3)
    ax.set(xlim=(0, 51), xlabel="File events", title="Reasons for the 69 original strict misses")
    save(fig, "06-miss-reasons", "Fixed-test 300 s Robust Z. All 153 events audited. Primary causes are mutually exclusive.")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    ablation = summary.query("window == 300 and strategy == 'T0' and model in ['robust_z','random_forest']")
    for ax, key, label in zip(axes, ["average_precision", "macro"], ["Pooled AP", "Mean well strict recall"]):
        ablation.pivot(index="mode", columns="model", values=key).plot.bar(
            ax=ax, rot=0, color=[BLUE, ORANGE], legend=ax is axes[0])
        ax.set(ylim=(0, 1), ylabel=label, xlabel="Feature mode")
    save(fig, "07-ablation", "Same four folds, 300 s window, T0. 482 file events in 33 eligible wells. M2 uses only missingness.")

    fig, ax = plt.subplots(figsize=(8.5, 4.7))
    for k, color in (("T0", BLUE), ("T1", ORANGE), ("T2", GRAY), ("T3", "#497f71")):
        points = chosen[f"robust_z/M0/300/{k}"]["folds"]
        x = [p["normal_new_per_hour"] for p in points]
        y = [p["strict"] / p["events"] for p in points]
        ax.scatter(x, y, color=color, label=k)
        for a, b, p in zip(x, y, points):
            ax.annotate(str(p["id"]), (a, b), xytext=(4, 4), textcoords="offset points", color=color, fontsize=8)
    ax.axvline(.3, color=ORANGE, linestyle="--", linewidth=1)
    ax.set(xlabel="New triggers per normal hour", ylabel="Strict hits / file events",
           title="Held-out alarm trade-off by fold")
    ax.legend(title="Strategy")
    save(fig, "08-alarm-tradeoff", "300 s Robust Z. Folds have 62, 80, 269 and 71 events. Budget line at 0.3/h. The 10% occupancy cap is checked separately.")

    case = audit[audit["primary_reason"].eq("C")].iloc[0]
    pred = pd.read_parquet(root / "results/v0.2.0/alarm-traces.parquet", filters=[("instance", "=", case["instance"])])
    onset = pd.Timestamp(case["onset"])
    minutes = (pred["timestamp"] - onset).dt.total_seconds() / 60
    focus = minutes.between(-20, 35)
    pred, minutes = pred[focus], minutes[focus]
    fig, (ax, state) = plt.subplots(2, 1, figsize=(8.8, 4.6), sharex=True)
    ax.plot(minutes, pred["score"], color=BLUE, label="Archived score")
    ax.axhline(case["threshold"], color=ORANGE, linestyle="--", label="Threshold")
    ax.set(ylabel="Robust Z score", title=f"{case['well']} event {case['event']} — carried alarm")
    ax.legend()
    state.step(minutes, pred["alarm"].astype(int), where="post", color=ORANGE)
    state.set(yticks=[0, 1], yticklabels=["Off", "On"], xlabel="Minutes from labeled onset", ylabel="Alarm state")
    for a in (ax, state):
        a.axvline(0, color=GRAY, linestyle=":")
    save(fig, "09-carried-alarm", "Original fixed-test trace, 300 s windows at 30 s steps. The alarm crosses onset without a new trigger.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/release-figures"))
    args = parser.parse_args()
    generate(Path.cwd(), args.output)
