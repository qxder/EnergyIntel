# Cross-Well Generalization and Alarm Calibration for Offshore Well Anomaly Detection

## 1. Abstract

We audited a fixed snapshot of Petrobras 3W 2.0.0 containing 2,228 files, 76,587,318 observations and 40 anonymized real wells. The initial 300-second Robust Z-score baseline achieved AP 0.860 and F1 0.830, yet 83 of its 84 strict event detections came from one of eight test wells. In retrospective four-fold evaluation, an inner-calibrated alarm policy applied to the same held-out scores increased mean well-level strict detection from 22.4% to 65.1% over 33 eligible wells, while reducing normal-window alarm occupancy from 62.9% to 2.6%. The combined 0.515 new alarms per normal hour exceeded the research limit of 0.3. Two of four folds met both alarm budgets. These findings characterize the public benchmark and the sensitivity of alarms to their operating rule.

**中文摘要**　基于 Petrobras 3W 固定快照的 40 口真实井，研究窗口分类、跨井泛化和工业报警。原固定划分的 300 秒稳健 Z 分数获得 AP 0.860、F1 0.830，但 84 个严格命中中有 83 个来自同一口井。四折回顾性试验中，同一折外评分经 T1 校准后，33 口有标注异常井的等权严格检出率从 22.4% 升至 65.1%，正常窗占用从 62.9% 降至 2.6%。合并正常新误报为 0.515 次/小时，超过研究预算 0.3，只有 2/4 外折同时满足两项预算。

## 2. Introduction

历史生产数据可以回答模型对异常阶段的识别程度、换井后能否维持检测，以及报警机制是否搁置或放大了评分信号。单一全局 AP 无法回答这些工程问题。本研究依次做数据质量调查、固定井级基线、漏检审计、嵌套验证、缺失特征消融和同分数报警对照。

## 3. Related Work

Petrobras 3W 提供专家标注的真实、模拟与人工绘制事件。WILDS 将地点或群体变化纳入领域泛化评估，启发本项目按井分组。Tatbul 等指出时序异常通常跨区间，评价需要表达实际重叠。Che 等展示了缺失模式可能携带预测信息。这里用简单的消融和固定时长报警定义检验相关现象。 [3W 2.0.0](https://doi.org/10.1038/s41597-026-07225-z) · [WILDS](https://proceedings.mlr.press/v139/koh21a.html) · [时序区间评价](https://papers.neurips.cc/paper_files/paper/2018/hash/8f468c873a32bb0619eaeb2050ba45d1-Abstract.html) · [信息性缺失](https://doi.org/10.1038/s41598-018-24271-9)

## 4. Industrial Background

海上井由井筒、海底采油树与生产管线构成。压力、温度、节流阀和关断设备提供过程信号。异常标签包含井下安全阀意外关闭、流动不稳定等事件。运行状态字段与事件标签分别记录，过程变化及缺失可由多种原因造成。 [工业背景](../docs/industrial-background.md) · [变量字典](../docs/data-dictionary.md)

## 5. Dataset and Data Quality

固定提交为 `bfa7a6480c16fc14c81e64a5139080a1c6b80980`。2,228 个文件中有真实 1,119、模拟 1,089、人工 20 个，Parquet 共 1,873,131,359 字节。实读 40 口真实井，共 32,872,250 条真实观测，包括 14,570,142 正常、11,003,115 过渡、3,270,593 稳态异常及 4,028,400 空标签。固定树未发现 WELL-00017 和 WELL-00018。912 对文件时间范围同井重叠，其中 3,161,039 个去重后物理秒被多份文件引用。完整输入序列没有重复指纹。 [数据构成图](release-figures/02-dataset.png) · [缺失热力图](release-figures/03-missingness.png) · [真实重叠检查](v0.2.0/overlap-analysis.md)

## 6. Methodology

窗口计算以结束时刻及过去为限。处理极端值、有限前填、分段计算、均值、方差、极值、首尾差和缺失比例。训练井限定传感器选择和填补统计量。稳健 Z 分数用正常训练窗的中位数与 MAD 建立参考，输出最大偏离特征的均值。其他模型包括 Dummy、逻辑回归、Random Forest、HistGradientBoosting 和 Isolation Forest。跨井阶段采用四个既定核心模型及 Robust Z 窗口对照。

## 7. Experimental Protocol

固定基线按 24/8/8 井分训练、验证和测试。跨井阶段外层四折各 10 井，内层三折。从各自正常训练分数的经验分布取得分位尺度，按内层折外预测确定报警策略。预设候选范围、0.3 次/正常小时及 10% 正常窗占用在外测评价前记录。T1 是回顾性对照中重点解释的策略。 [流程图](release-figures/01-workflow.png) · [源码审计](../docs/methodology-audit.md) · [评价协议](../docs/evaluation-protocol.md)

## 8. Baseline Results

18 个配置共享 8 口测试井。按验证 AP 选出的 300 秒 Robust Z，在 231,481 个有标注窗上 AP 0.860、F1 0.830、Precision 0.858、Recall 0.804。严格命中 84/153，延迟中位 329 秒。每正常小时新误报约 0.261（187 次 / 2,581,301 秒），占用 17,654/85,977 个正常窗。83 个命中来自 WELL-00010，七个异常井等权检出 16.16%。 [基线图](release-figures/04-fixed-baseline.png) · [原报告](research-report.md)

## 9. Alarm Failure Analysis

独立状态机重算全部 153 个原事件。69 个漏检的主要原因包括始终未超阈 44 个、前序报警延续 24 个及连续确认不足 1 个。连续覆盖 60 秒的评价命中 108/153，分数和报警原记录保持一致。Dummy 正常阶段无新触发，但占用 85,977/85,977 个正常窗。 [漏检原因](release-figures/06-miss-reasons.png) · [延续案例](release-figures/09-carried-alarm.png)

## 10. Cross-Well Generalization

48 个折、模型、窗口及消融配置产生 96 个策略评价。每种可汇总的配置覆盖 40 井、482 个异常文件事件，其中 33 井有异常。300 秒 M0/T0 的合并 AP 为 Dummy 0.495、Robust Z 0.671、Random Forest 0.743、HistGradientBoosting 0.680。Robust Z 在 19/33 个异常井零命中。五路正常传感器距离与逐井严格检出率的描述 Spearman ρ 为 −0.127（33 井）。共用训练井和同井事件数量不均衡使这些统计不能解释物理根因。 [逐井结果](release-figures/05-well-detection.png) · [完整指标](v0.2.0/summary.csv)

## 11. Missingness Ablation

M0 保留原特征，M1 去显式缺失比例，M2 仅缺失比例，M3 用训练井稳定覆盖的公共测点。同条件下 M2 Random Forest 的 AP 为 0.670，阳性占比 0.495，新触发仅 1/482，正常窗占用约 82%。它可对标签产生排序能力，同时表明工业报警和窗口排序必须分别评估。M1 仍可通过填补值等形式间接保留缺失信息。 [消融图](release-figures/07-ablation.png) · [分层结果](v0.2.0/missingness-ablation.md)

## 12. Threshold and Alarm Calibration

| 同一 300 秒 Robust Z M0 折外分数 | T0 | T1 |
|---|---:|---:|
| 严格命中 | 102/482 | 176/482 |
| 33 个异常井的等权检出 | 22.4% | 65.1% |
| 连续重叠 ≥60 秒 | 409/482 | 164/482 |
| 正常窗报警占用 | 62.87% | 2.62% |
| 新报警/正常小时 | 1.336 | 0.515 |
| 正常新触发 | 5,406 | 2,086 |
| 严格命中延迟中位数 | 1,049 s | 809 s |
| 两项预算均合规的外折 | 0/4 | 2/4 |

两策略共享 14,570,142 正常秒。T1 牺牲部分持续覆盖，获得更多新触发命中并压低占用。**聚合误报率 0.515 次/小时仍超过 0.3 次/小时预算。** 至少 60 秒重叠与新触发要求独立，短报警可能只满足后者。 [校准权衡](release-figures/08-alarm-tradeoff.png) · [全策略](v0.2.0/threshold-calibration.md)

## 13. Statistical Uncertainty

固定种子 42，以井为单位重采样 4,000 次。T1 相对 T0 的等权井配对差为 42.6 个百分点，95% 百分位区间为 24.0 至 61.3。33 口适用井中 23 井改善，6 井变差。井内窗口及事件相关，外折训练集互有重叠。区间表征当前数据的井间变化。 [井级区间](v0.2.0/paired-wells.csv)

## 14. Discussion

原个案表明阈值不足和报警状态继承都会造成严格漏检。T1 说明在同一排名下可以改变工作点，然而其预算在部分未知井上迁移失败。正常均值差和缺失分布描述数据包络，无法单独说明失效的因果机制。

## 15. Limitations

**外部油田泛化和生产部署未验证。模拟增强未执行。** 原测试结果参与了研究问题构造。快照的真实井数、标签覆盖、稀有事件和上游历史插值限制外推。历史回放依赖已有专家标签做显示与复核，模型评估的是已发生事件。

## 16. Conclusion

公开工业数据可支持可复核的跨井异常检测研究。逐井、逐事件、报警占用和新误报的联合评价，比单一 AP 更能解释方法在预设预算下的表现。

## 17. Reproducibility

保留原版本归档、固定协议、随机种子、输入与制品哈希，并提供 CPU-only 命令。RC 独立从原预测复核全部配置，另在隔离目录重建固定数据流程和代表性模型。 [复现说明](../docs/reproducibility.md) · [RC 复核 JSON](rc-audit.json) · [原跨井报告](v0.2.0/research-report.md)

## 18. References

- Vaz Vargas et al. *3W Dataset 2.0.0: a realistic and public dataset with rare undesirable real events in oil wells*. Scientific Data 13, 949 (2026). [DOI](https://doi.org/10.1038/s41597-026-07225-z)
- Tatbul, Lee, Zdonik, Alam and Gottschlich. *Precision and Recall for Time Series*. NeurIPS (2018). [Proceedings](https://papers.neurips.cc/paper_files/paper/2018/hash/8f468c873a32bb0619eaeb2050ba45d1-Abstract.html)
- Koh et al. *WILDS: A Benchmark of in-the-Wild Distribution Shifts*. ICML (2021). [Proceedings](https://proceedings.mlr.press/v139/koh21a.html)
- Che, Purushotham, Cho, Sontag and Liu. *Recurrent Neural Networks for Multivariate Time Series with Missing Values*. Scientific Reports 8, 6085 (2018). [DOI](https://doi.org/10.1038/s41598-018-24271-9)
