"""Read-only historical replay and explanation for frozen outer-fold models."""

import joblib
import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from energyintel.crosswell import percentile
from energyintel.crosswell_alarm import alarm_state, read_json, seconds
from energyintel.data import read_config
from energyintel.features import window_features


def causal_scores(raw, frozen, cfg):
    # The replay feature input is explicitly sensor-only.
    sensors = list(dict.fromkeys(name.split("__")[0] for name in frozen["columns"]))
    inputs = raw[["timestamp", *sensors]].assign(**{"class": 0})
    windows = window_features(inputs, sensors, {0: "normal"}, [300], cfg["step"], 5, .90)[300]
    x = frozen["imputer"].transform(windows[frozen["columns"]])
    model = frozen["model"]
    z = np.abs(x - model.center) / model.scale
    k = max(1, z.shape[1] // 10)
    top = np.argsort(-z, axis=1, kind="stable")[:, :k]
    score = model.score_samples(x)
    leading = np.asarray(frozen["columns"])[top[:, 0]]
    leading_share = np.divide(z[np.arange(len(z)), top[:, 0]], score * k,
                              out=np.zeros_like(score), where=score > 0)
    return windows["timestamp"], score, leading, leading_share


def replay(raw_root, run, plan, cfg, report, instance, well, strategy, save=True, artifact_dir=None):
    if not instance:
        detail = pd.read_csv(report / "alarm-audit.csv")
        choices = detail[detail["well"].eq(well or "WELL-00010")]
        if choices.empty:
            raise ValueError("Provide --instance for a well absent from the historical audit")
        instance = choices.iloc[0]["instance"]
    path = (raw_root / instance).resolve()
    if not path.is_relative_to((raw_root / "dataset").resolve()) or not path.is_file():
        raise ValueError("The instance must be a cached official Parquet path under dataset/")
    well_name = path.name.split("_")[0]
    if well and well != well_name:
        raise ValueError("Well and instance disagree")
    fold = next(item["id"] for item in plan["folds"] if well_name in item["test"])
    fit_dir = run / f"fold{fold}-300-robust_z-M0"
    frozen = joblib.load(fit_dir / "model.joblib")
    policy = read_json(fit_dir / "calibration.json")["policies"][strategy]
    raw = pq.read_table(path).to_pandas(ignore_metadata=True)
    times, score, leading, shares = causal_scores(raw, frozen, cfg)
    ranks = percentile(score, frozen["reference"])
    reset = np.r_[True, np.diff(seconds(times)) != cfg["step"]]
    active, trigger = alarm_state(ranks, reset, policy["threshold"], policy["k"],
                                  policy["low"], policy["recovery"])
    _, phase_map, _ = read_config(raw_root)
    matched = raw.set_index("timestamp").reindex(times)
    frame = pd.DataFrame({"timestamp": times, "score": score, "percentile": ranks, "alarm": active,
        "trigger": trigger, "release": ~active & np.r_[False, active[:-1]] & ~reset,
        "threshold": policy["threshold"], "release_threshold": policy["low"], "leading_feature": leading,
        "leading_share": shares, "phase": matched["class"].map(phase_map).fillna("unlabeled").array,
        "state": matched["state"].array})
    # Replayed scores and triggers are checked against the locked test trace.
    archived = pd.read_parquet(fit_dir / f"{strategy}-predictions.parquet",
                               filters=[("instance", "=", instance.replace("\\", "/"))])
    for name in ("timestamp", "alarm", "trigger"):
        if not np.array_equal(frame[name], archived[name]):
            raise ValueError(f"Replay differs from archived {name}")
    np.testing.assert_allclose(frame["score"], archived["raw_score"], rtol=0, atol=1e-10)
    if not save:
        return frame
    stem = path.stem + "-" + strategy
    artifact_dir = artifact_dir or run.parent
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (report / "figures").mkdir(parents=True, exist_ok=True)
    frame.to_csv(artifact_dir / f"replay-{stem}.csv", index=False)
    event = frame.loc[frame["phase"].isin(["transient", "anomaly"]), "timestamp"]
    focus = event.iloc[0] if len(event) else frame["timestamp"].iloc[0]
    lo, hi = focus - pd.Timedelta(minutes=20), focus + pd.Timedelta(minutes=30)
    view = frame[frame["timestamp"].between(lo, hi)]
    stats = view["leading_feature"].value_counts()
    sensor = stats.index[0].split("__")[0]
    raw_view = raw[raw["timestamp"].between(lo, hi)]
    if not raw_view[sensor].notna().any():
        sensor = max((c for c in raw_view if c not in {"timestamp", "class", "state"}),
                     key=lambda c: raw_view[c].notna().sum())
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    unit = "MPa" if sensor.startswith("P-") or sensor == "PT-P" else read_config(raw_root)[2][sensor].split("[")[-1].strip("]")
    axes[0].plot(raw_view["timestamp"], raw_view[sensor] / (1e6 if unit == "MPa" else 1))
    missing = raw_view[sensor].isna()
    axes[0].scatter(raw_view.loc[missing, "timestamp"], np.repeat(0.05, missing.sum()), marker="|",
                    s=8, color="#bd603a", transform=axes[0].get_xaxis_transform(), label="Missing")
    axes[0].set_ylabel(f"{sensor} ({unit})")
    axes[1].plot(view["timestamp"], view["percentile"], color="#244d63", label="Score percentile")
    axes[1].axhline(policy["threshold"], color="#bd603a", linestyle="--", label="Trigger threshold")
    if policy["low"] is not None:
        axes[1].axhline(policy["low"], color="#757254", linestyle=":", label="Release threshold")
    a = view[view["alarm"]]
    axes[1].scatter(a["timestamp"], a["percentile"], s=7, color="#a94734", label="Active")
    for label, marker in (("trigger", "^"), ("release", "v")):
        p = view[view[label]]
        axes[1].scatter(p["timestamp"], p["percentile"], s=20, marker=marker, label=label.capitalize())
    axes[1].legend(fontsize=7, ncol=2)
    phase = view["phase"].map({"unlabeled": -1, "normal": 0, "transient": 1, "anomaly": 2})
    axes[2].step(view["timestamp"], phase, where="post")
    axes[2].set_yticks([-1, 0, 1, 2], ["Unknown", "Normal", "Transient", "Anomaly"])
    axes[2].set_xlabel("Recorded timestamp")
    fig.suptitle(f"Historical Research Replay | {well_name} | {strategy}")
    fig.autofmt_xdate()
    fig.tight_layout()
    output = report / "figures" / f"replay-{stem}.png"
    fig.savefig(output, dpi=145)
    plt.close(fig)
    return output


def explain(raw, cache, run, plan, cfg, reports):
    feature_results = []
    for fold in plan["folds"]:
        for model in ("random_forest", "hist_gradient_boosting"):
            location = run / f"fold{fold['id']}-300-{model}-M0/model.joblib"
            fit = joblib.load(location)
            if model == "random_forest":
                method = "fitted impurity importance"
                values = fit["model"].feature_importances_
                n, uncertainty = None, [None] * len(values)
            else:
                parts = [pd.read_parquet(cache / f"{part}-300.parquet", columns=["well", "label", *fit["columns"]],
                                         filters=[("well", "in", fold["test"]), ("label", ">=", 0)])
                         for part in ("train", "validation", "test")]
                x = pd.concat(parts, ignore_index=True).sample(n=1500, random_state=cfg["seed"])
                with threadpool_limits(4):
                    p = permutation_importance(fit["model"], fit["imputer"].transform(x[fit["columns"]]),
                                               x["label"], scoring="average_precision", n_repeats=2,
                                               random_state=cfg["seed"], n_jobs=1)
                method, n, values, uncertainty = "held-out permutation AP decrease", len(x), p.importances_mean, p.importances_std
            feature_results.extend({"fold": fold["id"], "model": model, "feature": column, "method": method,
                                    "sample_windows": n, "importance": value, "std": std}
                                   for column, value, std in zip(fit["columns"], values, uncertainty))
    out = pd.DataFrame(feature_results)
    out.to_csv(reports / "feature-importance.csv", index=False)
    audit = pd.read_csv(reports / "alarm-audit.csv")
    chosen = [
        ("hit", audit[audit["well"].eq("WELL-00010") & audit["strict"]].iloc[0]),
        ("miss", audit[audit["well"].eq("WELL-00001") & ~audit["strict"]].iloc[0]),
        ("miss", audit[audit["well"].eq("WELL-00024") & ~audit["strict"]].iloc[0]),
        ("hit", audit[audit["well"].eq("WELL-00020") & audit["strict"]].iloc[0]),
        ("carried", audit[audit["primary_reason"].eq("C")].iloc[0]),
    ]
    lines = ["# 冻结模型的可解释性回顾", "",
             "Robust Z 的贡献信息来自构成 Top 10% 平均分的输入偏差，"
             "下表记录对应折外模型在原标注起点后的第一个可评分窗。"
             "Random Forest 使用拟合树的杂质下降，HistGradientBoosting 使用每个外层测试折中"
             "固定抽取的 1,500 个有标签窗和两次特征置换，记录 AP 降幅。"
             "任何重要性都不代表故障根因，相关特征可能分担重要性。", "",
             "| 井 | 事件 | 原报警 | 领先特征 | 在该窗异常评分中的份额 |",
             "|---|---:|---|---|---:|"]
    for status, item in chosen:
        frame = replay(raw, run, plan, cfg, reports, item["instance"], item["well"], "T0", save=False)
        row = frame[frame["timestamp"].ge(pd.Timestamp(item["onset"]))].iloc[0]
        lines.append(f"| {item['well']} | {item['event']} | {status} | {row.leading_feature} | {row.leading_share:.1%} |")
    lines += ["", "[逐折机制与数值](feature-importance.csv) · [真实病例图](research-report.md#典型案例)"]
    (reports / "interpretability.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
