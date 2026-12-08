# EnergyIntel

基于 Petrobras 3W 数据集开展跨井异常检测的独立、可复现研究，涵盖海上油井的泛化与报警校准。

[English README](README.md) · [最终研究报告](reports/final-research-report.md) · [独立复核](docs/final-review-summary.md)

**v1.0.0 研究版。** 原 8 井测试中，300 秒 Robust Z 的 AP 为 **0.860**，84 个严格命中有 **83 个来自同一口井**。40 井四折回顾性研究中，同一评分下的 T1 将等权井严格检出率从 **22.4% 提至 65.1%**，正常窗报警占用从 **62.9% 降至 2.6%**。合并后每正常小时新误报 **0.515 次**，超过 **0.3 次**的研究预算。只有 **2/4** 外折同时满足两项预算。

![40 口测试井的严格事件检出率，括号标明文件事件数](reports/release-figures/05-well-detection.png)

## 研究问题与方法

评分及阈值在换井后是否稳定？传感器缺失本身能携带多少排序信息？如何在同时考虑新误报和持续占用时评价报警？流程从固定版本文件校验开始，按井划分后构造因果窗口和内折校准，再报告外折逐窗、逐事件、逐井及报警负担。 [流程图](reports/release-figures/01-workflow.png) · [方法审计](docs/methodology-audit.md) · [评价协议](docs/evaluation-protocol.md)

Petrobras 3W Dataset 2.0.0 固定于 `bfa7a6480c16fc14c81e64a5139080a1c6b80980`，实读 2,228 个 Parquet、76,587,318 条观测、40 口真实匿名井。模型使用真实实例。 [固定上游](https://github.com/petrobras/3W/tree/bfa7a6480c16fc14c81e64a5139080a1c6b80980/dataset) · [数据质量图](reports/release-figures/02-dataset.png)

| 实验 | 实测结果 |
|---|---|
| 固定划分基线 | 300 秒 Robust Z，AP 0.860、F1 0.830、严格命中 84/153。 |
| 原漏检审计 | 未超阈 44，既有报警延续 24，确认不足 1。 |
| 跨井策略对照 | 同一评分下，T0 与 T1 严格命中从 102/482 到 176/482，宏平均覆盖 33 个有异常标注的井。 |
| 缺失模式 | 仅缺失率的 Random Forest AP 0.670，严格命中 1/482。 |

## Windows 快速开始

在已授权的克隆或本地工作区根目录运行 PowerShell。

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
uv sync --locked --python 3.12
uv run --locked energyintel data download
uv run --locked energyintel data verify-samples --output reports/reproduced/feasibility.json
uv run --locked energyintel data audit --scope sample --output reports/reproduced/data-audit-sample.json
uv run --locked energyintel data sql --audit reports/reproduced/data-audit-sample.json --output reports/reproduced/sql-sample
```

训练需要完整固定快照。复现说明包含官方归档下载、基线准备与训练、四折研究、消融和图表。 [复现说明](docs/reproducibility.md) · [SQL 导读](sql/README.zh-CN.md)

已有原始本地归档时，可回放历史记录并输出到独立目录。 [历史回放图](reports/v0.2.0/figures/replay-WELL-00010_20171218180131-T3.png)

```powershell
uv run --locked energyintel crosswell replay --run results/v0.2.0/3a141b78a8ca8cc3 --instance dataset/2/WELL-00010_20171218180131.parquet --strategy T3 --output reports/reproduced/replay
```

## 目录与学习

| 目录 | 内容 |
|---|---|
| `src/energyintel/` | 读数、特征、训练、报警和回放 |
| `configs/`、`experiments/` | 配置、分组及冻结协议 |
| `reports/`、`notebooks/` | 原报告、最终图表和已执行的 EDA |
| `sql/`、`tests/`、`docs/` | SQL、离线测试和学习材料 |

[学习手册](docs/learning-guide.zh-CN.md) · [18 步代码导读](docs/code-walkthrough.zh-CN.md) · [30 道面试问题](docs/interview-guide.zh-CN.md) · [简历草稿](docs/resume-project.zh-CN.md)

## 限制、引用与许可

单一公开快照的回顾性研究。模拟增强未执行，外部油田验证和实际生产部署仍未验证。报警指向已记录异常，告警预算用于研究比较。

请引用 EnergyIntel、Petrobras 3W 与数据论文。原创代码采用 MIT。原数据和本项目数据衍生图表适用 CC BY 4.0 的署名要求。 [引用文件](CITATION.cff) · [数据论文](https://doi.org/10.1038/s41597-026-07225-z) · [许可](LICENSE) · [归属说明](NOTICE)
