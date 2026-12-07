# DuckDB 工业数据查询

从仓库根目录运行。将 `--audit` 指向全量审计 JSON 可以对完整库存执行同样的查询。

```powershell
uv run --locked energyintel data sql --audit reports/data-audit-sample.json --output reports/sql/sample
```

查询入口先登记实例表、官方标签映射、事件名称，并将审计清单中的 Parquet 路径登记为 `observations` 视图。DuckDB 直接读入物理列。每个 SQL 文件可在上述视图建立后独立执行。 [Python 查询入口](../src/energyintel/sql.py)

| 查询 | 练习要点 |
|---|---|
| [01 事件实例数量](01_event_counts.sql) | `GROUP BY` 将 `event` 与 `source` 分组，`JOIN` 补充官方描述，`COUNT(*)` 的单位是文件。 |
| [02 真实井观测数](02_real_well_observations.sql) | `WHERE` 筛选真实实例。CTE 先按井累加行数，`DENSE_RANK` 排名并保留并列。 |
| [03 变量缺失率](03_missing_by_variable.sql) | `UNPIVOT INCLUDE NULLS` 让每个变量保留原行数作为分母。分子包含 SQL NULL 和 NaN。 |
| [04 标签阶段均值](04_real_phase_means.sql) | 两次 `JOIN` 将来源和官方阶段附到传感器行。每个均值旁给出该传感器的有效样本数。 |
| [05 事件持续时间](05_event_duration.sql) | 先在 CTE 中计算每个文件时间跨度，再按事件和来源汇总中位数。正标签跨度包括已标注的过渡和异常，可能包含两者之间的时间间隔。 |
| [06 模型结果对比](06_model_comparison.sql) | 在共同测试集结果中按窗口与 AP 排序，同时查看拟合时间和模型体积。 |
| [07 分井表现](07_per_well.sql) | 窗口函数在同一模型和窗口内对井级 AP 排名，保留正负类和事件分母。 |
| [08 误报和漏报](08_error_rates.sql) | 将逐窗 FPR、FNR 与每正常小时报警次数并列，并检查各自分母。 |

练习时先手算一个事件的文件数和一口井的观测数，再核对查询结果。首批样本中的 WELL-00002 有两个实例，分别包含 10,771 和 10,667 条记录。 [已执行查询](../reports/sql/sample/)

运行 `energyintel compare --run $run` 后可查看 06–08 的输出。查询入口把真实测试指标与井级指标注册为 `model_metrics` 和 `well_metrics`。 [执行结果](../reports/sql/) · [结果查询入口](../src/energyintel/report.py)
