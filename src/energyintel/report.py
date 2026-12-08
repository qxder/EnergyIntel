"""Summarize completed test configurations and generate research evidence."""

import json
from collections import Counter
from pathlib import Path

import duckdb
import matplotlib
import pandas as pd
import pyarrow.parquet as pq

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from energyintel.data import VERSION, invalid_sensor, read_config, write_json
from energyintel.experiments import prepared_for


def load_results(run, metrics):
    info = json.loads((run / "run.json").read_text(encoding="utf-8"))
    records = [json.loads(file.read_text(encoding="utf-8")) for file in metrics.glob("[0-9]*.json")]
    if not records:
        raise ValueError("No held-out metrics. Run evaluate before report.")
    return info, sorted(records, key=lambda row: (row["length_seconds"], row["model"]))


def export_comparison(records, output, sql_dir):
    output.mkdir(parents=True, exist_ok=True)
    model = pd.DataFrame([{**{k: row[k] for k in (
        "model", "length_seconds", "fit_seconds", "test_infer_seconds", "model_bytes"
    )}, **row["test_windows"], **row["test_events"]} for row in records])
    wells = pd.DataFrame([{"model": row["model"], "length_seconds": row["length_seconds"],
                           "well": well, **metrics["windows"], **metrics["events"]}
                          for row in records for well, metrics in row["per_well"].items()])
    with duckdb.connect() as connection:
        connection.register("model_metrics", model)
        connection.register("well_metrics", wells)
        for path in sorted(sql_dir.glob("0[6-8]_*.sql")):
            connection.execute(path.read_text(encoding="utf-8")).fetchdf().to_csv(
                output / (path.stem + ".csv"), index=False)
    return model


def plot_research(records, selected, root, metrics, predictions, figures):
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    frame = pd.DataFrame([{"model": r["model"], "window_seconds": r["length_seconds"],
                           "average_precision": r["test_windows"]["average_precision"],
                           "median_delay": r["test_events"]["median_delay_s"]} for r in records])
    for name, model in frame.groupby("model"):
        model = model.sort_values("window_seconds")
        axes[0].plot(model["window_seconds"], model["average_precision"], marker="o", label=name)
        axes[1].plot(model["window_seconds"], model["median_delay"], marker="o")
    axes[0].set(xlabel="Window (s)", ylabel="Average precision", title="Held-out window classification")
    axes[1].set(xlabel="Window (s)", ylabel="Median delay (s)", title="Detected events only")
    axes[0].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.set_xticks(sorted(frame["window_seconds"].unique()))
    fig.tight_layout()
    fig.savefig(figures / "baseline-window-comparison.png", dpi=150)
    plt.close(fig)
    tag = f"{selected['length_seconds']}-{selected['model']}"
    cases = json.loads((metrics / "events" / f"{tag}.json").read_text(encoding="utf-8"))
    cases = [row for row in cases if row["detected"]]
    if not cases:
        return None
    cases.sort(key=lambda x: x["delay_seconds"])
    case = cases[len(cases) // 2]
    predictions = pd.read_parquet(predictions / f"{tag}.parquet", filters=[("instance", "=", case["instance"])])
    _, phases, definitions = read_config(root)
    candidates = [name for name in definitions if name.startswith(("P-", "T-"))]
    raw = pq.read_table(root / case["instance"], columns=["timestamp", "class", *candidates])
    raw = raw.to_pandas(ignore_metadata=True)
    onset = pd.Timestamp(case["onset"])
    first = pd.Timestamp(case["first_valid_alarm"])
    left, right = onset - pd.Timedelta(minutes=20), first + pd.Timedelta(minutes=20)
    raw = raw[raw["timestamp"].between(left, right)].copy()
    scores = predictions[predictions["timestamp"].between(left, right)]
    for name in candidates:
        raw[name] = raw[name].mask(invalid_sensor(name, raw[name].to_numpy()))
    pressure = [name for name in candidates if name.startswith("P-") and raw[name].nunique() > 1]
    temperature = [name for name in candidates if name.startswith("T-") and raw[name].nunique() > 1]
    sensors = sorted(pressure, key=lambda name: (name != "P-TPT", -raw[name].count()))[:1]
    sensors += sorted(temperature, key=lambda name: (name != "T-TPT", -raw[name].count()))[:1]
    fig, axes = plt.subplots(len(sensors) + 2, 1, figsize=(10, 4 + 2 * len(sensors)), sharex=True)
    for axis, sensor in zip(axes, sensors):
        pressure_unit = sensor.startswith("P-")
        axis.plot(raw["timestamp"], raw[sensor] / 1e6 if pressure_unit else raw[sensor], color="#2d5776")
        axis.set_ylabel(f"{sensor} ({'MPa' if pressure_unit else '°C'})")
    score_ax, label_ax = axes[-2:]
    score_ax.plot(scores["timestamp"], scores["score"], color="#2d5776", label="Model score")
    score_ax.axhline(selected["threshold"], color="#ad6637", linestyle="--", label="Validation threshold")
    score_ax.scatter(scores.loc[scores["alarm"], "timestamp"], scores.loc[scores["alarm"], "score"],
                     color="#a13428", s=9, label="Active alarm")
    score_ax.set_ylabel("Anomaly score")
    score_ax.axvline(onset, color="#555555", linestyle=":", label="Labeled onset")
    score_ax.axvline(first, color="#a13428", linestyle=":", label="First valid alarm")
    score_ax.legend(loc="upper left", fontsize=8, ncol=2)
    labels = raw["class"].map({i: {"normal": 0, "transient": 1, "anomaly": 2}[phase]
                               for i, phase in phases.items()}).fillna(-1)
    label_ax.step(raw["timestamp"], labels, where="post", color="#2d5776")
    label_ax.set_yticks([-1, 0, 1, 2], ["Unlabeled", "Normal", "Transient", "Anomaly"])
    label_ax.set_xlabel("Petrobras timestamp")
    for ax in axes:
        if ax is not score_ax:
            ax.axvline(onset, color="#555555", linestyle=":")
            ax.axvline(first, color="#a13428", linestyle=":")
        ax.grid(alpha=0.18)
    fig.suptitle(f"{case['well']} · event {case['event']} · real · onset and first valid alarm")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(figures / "real-detection-case.png", dpi=150)
    plt.close(fig)
    return case


def alarm_occupancy(predictions, record):
    path = predictions / f"{record['length_seconds']}-{record['model']}.parquet"
    normal = pd.read_parquet(path, columns=["alarm"], filters=[("label", "=", 0)])
    return int(normal["alarm"].sum()), len(normal)


def fmt(value, digits=3):
    return "不可计算" if value is None else f"{value:.{digits}f}"


def results_table(records):
    lines = ["| 窗口 s | 模型 | Precision | Recall | F1 | 平衡准确率 | PR-AUC | AP | ROC-AUC | FPR | FNR | 事件命中 | 延迟中位数 s | 正常误报/小时 | 拟合 s | 测试推理 s | 模型 KiB |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in records:
        window, event = row["test_windows"], row["test_events"]
        values = [fmt(window[k]) for k in ("precision", "recall", "f1", "balanced_accuracy",
                  "pr_auc", "average_precision", "roc_auc", "false_positive_rate", "false_negative_rate")]
        values += [f"{event['detected_events']}/{event['events']}", fmt(event["median_delay_s"], 1),
                   fmt(event["false_alarms_per_normal_hour"]), fmt(row["fit_seconds"], 2),
                   fmt(row["test_infer_seconds"], 2), fmt(row["model_bytes"] / 1024, 1)]
        lines.append(f"| {row['length_seconds']} | {row['model']} | " + " | ".join(values) + " |")
    return "\n".join(lines)


def research_report(run, results, audit_file, root, output, sql_dir):
    metrics = results / "metrics" / run.name
    info, records = load_results(run, metrics)
    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    export_comparison(records, output / "sql", sql_dir)
    best = max(records, key=lambda row: (row["validation_windows"]["average_precision"] or 0,
                                        -row["length_seconds"], row["model"]))
    predictions = results / "predictions" / run.name
    case = plot_research(records, best, root, metrics, predictions, output / "figures")
    window, event = best["test_windows"], best["test_events"]
    sources = audit["by_source"]
    split = info["split"]
    split_text = "、".join(
        f"{name} {len({i['well'] for i in group})} 井/{len(group)} 实例" for name, group in split.items()
    )
    best_name = f"{best['model']}（{best['length_seconds']} 秒）"
    well_rows = [(well, stats["windows"]["average_precision"], stats["windows"]["positive_windows"],
                  stats["events"]["detected_events"], stats["events"]["events"])
                 for well, stats in best["per_well"].items()]
    well_stats = [value for _, value, *_ in well_rows if value is not None]
    by_missing = best["by_missingness"]
    missing_lines = [
        f"| {name} | {stats['labeled_windows']:,} | {stats['positive_windows']:,} | "
        f"{fmt(stats['average_precision'])} | {fmt(stats['recall'])} |" for name, stats in by_missing.items()
    ]
    window_lines = []
    for item in sorted((r for r in records if r["model"] == best["model"]), key=lambda r: r["length_seconds"]):
        w, e = item["test_windows"], item["test_events"]
        window_lines.append(f"{item['length_seconds']} s 的 AP 为 {fmt(w['average_precision'])}，"
                            f"命中 {e['detected_events']}/{e['events']}，"
                            f"命中事件延迟中位数为 {fmt(e['median_delay_s'],1)} s")
    stat = next((r for r in records if r["model"] == "robust_z" and
                 r["length_seconds"] == best["length_seconds"]), None)
    machine = max((r for r in records if r["model"] not in {"dummy", "robust_z"} and
                   r["length_seconds"] == best["length_seconds"]),
                  key=lambda row: row["test_windows"]["average_precision"] or 0, default=None)
    model_text = (f"同一窗口长度的机器学习基线中，{machine['model']} 测试 AP 最高，"
                  f"为 {fmt(machine['test_windows']['average_precision'])}。"
                  if machine else "")
    if stat and best["model"] != "robust_z":
        model_text += f"同窗稳健统计 AP 为 {fmt(stat['test_windows']['average_precision'])}。"
    well_text = f"可计算 AP 的井内范围为 {min(well_stats):.3f} 至 {max(well_stats):.3f}。" if well_stats else ""
    case_text = (f"案例井为 {case['well']}，事件 {case['event']}，"
                 f"从标注起始到首次有效告警 {case['delay_seconds']:.0f} 秒。"
                 f" [检测图](figures/real-detection-case.png)" if case else "所选模型没有可绘制的成功检测。")
    prepared = json.loads((prepared_for(run, info) / "split.json").read_text(encoding="utf-8"))
    counts = {part: dict(sorted(Counter(i["event"] for i in group).items())) for part, group in split.items()}
    event_coverage = "\n".join(f"| {event} | " + " | ".join(str(counts[part].get(event, 0)) for part in split) + " |"
                               for event in sorted(map(int, audit["events"])))
    concentration = max(well_rows, key=lambda row: row[3])
    best_active, best_normal = alarm_occupancy(predictions, best)
    dummy = next((row for row in records if row["model"] == "dummy" and
                  row["length_seconds"] == best["length_seconds"]), None)
    dummy_active, dummy_normal = alarm_occupancy(predictions, dummy) if dummy else (0, 0)
    report = f"""# 基于 Petrobras 3W 数据集的海上油井工业时序异常检测对比研究

## 摘要

使用固定 Petrobras 3W {VERSION} Git 快照，在真实油井独立划分上对比六种传统基线和 60、300、900 秒窗口。共报告 {len(records)} 项真实测试。按验证集 AP 选择的配置为 {best_name}，独立测试 AP {fmt(window['average_precision'])}，逐窗 F1 {fmt(window['f1'])}，有效检测 {event['detected_events']}/{event['events']} 个有标注异常的实例。

## 引言与工业背景

研究比较跨真实海上井的当前异常判别与事件发生后的首次可信报警。压力、温度及阀门是不同位置或设备的过程测量。工业告警需要同时降低漏检与持续误报。 [工业背景与事件](../docs/industrial-background.md)

## 相关工作

3W v1 首次发布了具有稀有海上异常事件的公开工业时序。2.0.0 扩充过程变量和运行状态标注。本文采用稳健标准分数、逻辑回归、随机森林、直方图梯度提升与 Isolation Forest，另设 Dummy 类先验基线。 [3W v1](https://doi.org/10.1016/j.petrol.2019.106223) · [3W v2](https://doi.org/10.1038/s41597-026-07225-z)

## 数据集与数据质量

固定上游提交 `{audit['upstream_commit']}`。实读 {audit['total']['instances']:,} 个文件、{audit['verified_parquet_bytes']:,} 字节和 {audit['total']['rows']:,} 条观测。真实 {sources['real']['instances']:,}、模拟 {sources['simulated']['instances']:,}、人工构造 {sources['drawn']['instances']:,} 个实例。真实匿名井实数为 {len(audit['by_well'])}。官方资料给出 42 井，固定快照文件名中缺少 WELL-00017 和 WELL-00018，采用实读口径。

真实观测中有 {sources['real']['phases']['unlabeled']:,} 条无 `class` 标签。共有 {len(audit['same_well_overlaps']):,} 对同井文件时间范围重叠，完整输入序列指纹重复组 {len(audit['identical_series'])} 个。原始数字、非有限值、粗筛异常及缺失数据保留于审计。 [全量审计](data-audit.md) · [变量字典](../docs/data-dictionary.md)

## 方法与实验设置

划分为 {split_text}。先按匿名井和相同输入序列分组，再切窗，自动验证井、实例及序列指纹无交集。稀少类别不保证在全部集合出现。所有配置共享同一真实井划分。

| 事件目录 | 训练实例 | 验证实例 | 测试实例 |
|---:|---:|---:|---:|
{event_coverage}

时间戳排序后删除有冲突风险的重复时刻，并在非一秒间隔断开窗口。每秒读数只进入其后结束的窗口。异常目标为结束时刻官方 `class` 处在过渡或稳定异常阶段，正常为 0。空标签保持无效，作为评分时序保留。删除非有限值、超出阀门取值和极端压力温度失真仅作用于模型输入。有限前填最多 {info['config']['forward_fill_seconds']} 秒。

从训练井按有效覆盖选出的输入为 {', '.join(prepared['selected_sensors'])}。每个传感器提取均值、标准差、最小值、最大值、末值、首尾差与原始窗口缺失比例。窗口步长 {info['config']['step_seconds']} 秒，单模型以训练随机种子 {info['config']['seed']} 最多拟合 {info['config']['max_fit_windows']:,} 个训练窗口。稳健统计和 Isolation Forest 使用训练正常窗口，其他模型利用训练二元标签，模型填补与逻辑回归标准化仅拟合训练样本。

实验 A 使用真实数据。实验 B 原计划保持真实训练、验证、测试井相同，在训练分区引入来源可核验的模拟实例。官方说明模拟来自 OLGA 单井模型，公开文件缺少其匿名井映射，无法排除关联测试井。实验 B 未运行，独立真实测试结果无法回答模拟增强收益。人工构造实例保留在审计和 EDA。

阈值由验证集窗口 F1 最大化确定。连续报警窗口数在验证集比较事件召回与每小时正常误报。事件起点取首个过渡或异常标签。一个文件的有标注事件为评价单元，只有事件开始后在异常标签时新触发的连续报警记为命中。开始前的误报另计。误报率分母为测试文件中的各正常标注秒数。长窗启动时可能无可评分窗口，相关事件保留在漏检分母。告警时长按连续输出间隔估算。

## 结果

PR-AUC 为 PR 曲线梯形积分，AP 为按召回增量加权的平均精确率。Dummy 的 AP 给出与正类比例直接对应的参考。延迟中位数只汇总命中事件，各配置的混淆矩阵、分母与每井指标见结果清单。

{results_table(records)}

## 错误分析与研究问题

- **RQ1**　按验证 AP 选定 {best_name}。测试 AP 为 {fmt(window['average_precision'])}，F1 为 {fmt(window['f1'])}。{model_text} 逐窗 F1 和事件命中率可能给出不同排名。
- **RQ2**　模拟来源与真实井的可核验关系不足，实验 B 缺少可报告的独立测试。
- **RQ3**　保持模型类型和井划分一致，{'，'.join(window_lines)}。命中数会改变延迟统计的样本构成。
- **RQ4**　{well_text} {concentration[0]} 贡献了总命中事件中的 {concentration[3]}/{event['detected_events']}，说明整体结果集中于少数井。下表同时列出各井实际正类窗口和事件分母。
- **RQ5**　所选模型测试中正类窗口 {window['positive_windows']:,}/{window['labeled_windows']:,}，阴性窗口 {window['negative_windows']:,}。缺失分层按窗口内已选变量的原始平均缺失比例计算。阶段及井构成会影响各层结果。

| 井 | AP | 正类窗口 | 命中事件 |
|---|---:|---:|---:|
{chr(10).join(f'| {well} | {fmt(ap)} | {n:,} | {detected}/{total} |' for well, ap, n, detected, total in well_rows)}

| 缺失分层 | 有标注窗口 | 正类窗口 | AP | Recall |
|---|---:|---:|---:|---:|
{chr(10).join(missing_lines)}

所选模型混淆矩阵为 TN {window['tn']:,}、FP {window['fp']:,}、FN {window['fn']:,}、TP {window['tp']:,}。事件漏检 {event['missed_events']}，正常误报 {event['normal_false_alarms']} 次，分母 {event['normal_seconds']:,} 秒。其中事件起点前 {event['pre_onset_false_alarms']} 次。命中延迟统计样本为 {event['delay_n']} 个，中位数 {fmt(event['median_delay_s'],1)} 秒，90 分位数 {fmt(event['p90_delay_s'],1)} 秒。{case_text}

所选模型在 {best_active:,}/{best_normal:,} 个正常可评分窗持续报警，同窗 Dummy 为 {dummy_active:,}/{dummy_normal:,}。误报次数只计在正常标签时触发的报警。持续跨入正常阶段的报警体现在占用窗数。原始窗口为离线可用性，生产情境中的值班负担还取决于告警归并策略。

## 讨论与局限

同井文件可以共享历史观测。整井隔离保护跨分区独立性，分区内窗口和事件结果仍可能相关。公开源的 1 Hz 曲线包含历史线性插值，离线滚动计算的因果性不能验证上游采集可用时刻。事件时间来自专家标注，检测延迟相对此标记。单次井级划分、真实数据不平衡及生产工况覆盖限制了推广范围。项目不具备部署到真实生产决策所需的前瞻验证和校准。

## 结论

固定快照可用于复现真实跨井异常检测。对所选配置，窗口级区分能力和有限误报条件下的事件命中应联合解读。模拟训练收益需要通过可证实独立的来源继续验证。

## 参考资料

- Petróleo Brasileiro S.A. (Petrobras). The 3W Project. [官方仓库](https://github.com/petrobras/3W)
- Vaz Vargas 等，Scientific Data 13, 949 (2026)。 [3W 2.0.0 数据描述](https://doi.org/10.1038/s41597-026-07225-z)
- Breiman, Machine Learning 45, 5–32 (2001)。 [Random Forests](https://doi.org/10.1023/A:1010933404324)
- Liu、Ting 与 Zhou，ICDM (2008)。 [Isolation Forest](https://doi.org/10.1109/ICDM.2008.17)
- Pedregosa 等，JMLR 12, 2825–2830 (2011)。 [scikit-learn](https://jmlr.org/papers/v12/pedregosa11a.html)
- [PyArrow](https://arrow.apache.org/docs/python/) · [NumPy](https://numpy.org/) · [pandas](https://pandas.pydata.org/) · [DuckDB](https://duckdb.org/) · [Matplotlib](https://matplotlib.org/)
"""
    (output / "research-report.md").write_text(report, encoding="utf-8")
    write_json(output / "baseline-metrics.json", {
        "run": run.name, "upstream_commit": info["upstream_commit"], "git_commit": info["git_commit"],
        "selected_by_validation": best["experiment_id"], "split_summary": {
            name: {"wells": sorted({i["well"] for i in group}), "instances": len(group),
                   "event_counts": counts[name]} for name, group in split.items()
        }, "records": [{k: v for k, v in record.items() if k not in {"model_path"}} for record in records]
    })
    return best
