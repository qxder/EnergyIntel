# 简历与申请描述草稿

仅供开发者核实后选用。写入简历前应确认自己能独立复现相应流程和解释局限。项目使用 AI 辅助开发。以下描述不主张企业合作、实习经历或生产部署。

## 中文简历三条

- 基于 Petrobras 3W 固定快照研究海上井异常检测，核验 2,228 个 Parquet 与 7,658 万条观测，使用 PyArrow、Pandas 和 DuckDB 建立数据质量与重复观测分析。
- 设计 40 口真实油井的四折外层与三折内层分组验证，完成 48 个配置和 96 项策略评价，分别汇报窗口、文件事件、井级和报警负担指标。
- 从归档预测复核 153 个标注事件，解释 69 个严格漏检。同分数下的回顾性策略对照将等权井检出由 22.4% 提至 65.1%，但只有 2/4 外折符合两项研究报警预算。

## English résumé bullets

- Audited 2,228 Parquet files and 76.6 million observations from a pinned Petrobras 3W snapshot using PyArrow, pandas and DuckDB.
- Evaluated cross-well anomaly detection with a four-outer and three-inner grouped design over 40 real wells, covering 48 configurations and 96 held-out policy evaluations.
- Recomputed alarm traces for 153 labeled events and explained 69 strict misses. Under the same retained scores, calibration raised mean per-well detection from 22.4% to 65.1%, with two of four folds meeting both research alarm budgets.

## 60 秒介绍

**中文**　我做的是一个基于公开海上油井数据的研究项目。最初的模型窗口 AP 是 0.860，但 84 个事件命中有 83 个集中在一口井。我用逐秒标签还原了报警，发现漏检既来自分数不足，也来自已经开启的报警没有重新触发。随后做四折真实井回顾性验证，比较在同一分数上的报警规则，观察到等权井检出改善和占用下降，同时正常新误报仍超过研究预算。

**English**　EnergyIntel examines anomaly detection and alarm behavior in public offshore well records. A fixed-split baseline reached AP 0.860, yet 83 of its 84 strict detections occurred in one well. The project reconstructs alarm states and uses nested well-group validation to study transfer, missingness and calibration. One retrospective policy improved mean per-well detection while reducing normal alarm occupancy. It still exceeded the aggregate false-alarm budget.

## 三分钟技术介绍

先讲工业问题与固定快照。数据为历史传感器序列，事件标签按时间点定义并保留未知阶段。再介绍窗口仅用过去数据，训练井选择测点并拟合填补器。固定划分发现单井贡献过大，因此重新核查评分阈值、连续确认和新边沿，把漏检分成 44 个未超阈、24 个延续报警和 1 个确认不足。介绍四折外层和三折内层的校准顺序，并解释为何共用测试井时需要配对对比。最后给出 T1 的 65.1% 等权检出、2.6% 占用及 0.515 次/正常小时新误报，说明真实油田泛化和模拟增强仍需独立证据。

## 定向版本

| 方向 | 讲述重点 |
|---|---|
| 工业数字化与工业软件 | 面向中海油数智化、SLB 工业技术等岗位的讨论重点是区分新误报和持续占用、验证告警预算的跨井迁移、展示历史回放的工程意义。 |
| 数据分析 | 从原始 Parquet、SQL、缺失和重复记录入手，说明图表和指标如何追溯到真实观测与分母。 |
| AI 或数据科学研究 | 介绍分组嵌套验证、同评分策略对照、缺失消融与井级重采样，保留负面结果与可检验假设。 |
| 信息系统硕士及海外 CS 申请 | 说明信息管理背景如何支持工业数据质量、井级隔离、实验数据谱系、复现接口和研究决策。 |

数字与实际范围见 [RC 复核](final-review-summary.md)。
