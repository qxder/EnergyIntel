# EnergyIntel 开发记录

## v1.0.0 Research Release 本地准备

- RC 人工文档审核已通过。正式版包及引文版本统一为 1.0.0，发布说明见 [Release Notes](RELEASE_NOTES_v1.0.0.md)。
- 40 项 CPU 测试复验通过。双语 README 与审核摘要的结果和预算一致。九张 PNG 均可解码，九张 SVG 均可解析，研究报告逐一引用。
- 项目继续使用 EnergyIntel contributors 集体署名。3W 数据集存档署名与数据论文作者按照各自 DOI 元数据核对。原创代码 MIT，原数据及署名衍生结果 CC BY 4.0。
- 本地全部 Git 对象的常见凭据及私人路径模式扫描无命中。可发布历史的最大对象为 837,536 字节的 EDA Notebook，无原始数据、模型权重及私有配置。一份约 19.15 MiB 的既有不可达数据审计 JSON 仅保留在本地对象库。
- 历史验收中的全量审计 JSON 是本地产物，该链接在运行全量数据审计后可用。报警预算和外部泛化限制已披露。 [复现说明](docs/reproducibility.md) · [审核摘要](docs/final-review-summary.md)

## v1.0.0 RC 独立复核

- 起点为当前分支的 `d4ddf53`。原 v0.1.0 制品通过冻结清单核对，2,228 个原始 Parquet 逐个核验 SHA-256、Git blob 和行数。
- 使用独立的逐窗报警状态机从预测重算 18 个历史基线和 96 项折外评价，复现主要汇总。记录在 [RC 审计 JSON](reports/rc-audit.json)。
- 旧研究报告与历史制品保留。RC 的代码修复和复现产物分开记录。

## v1.0.0 RC 交付

- 当前候选为 `1.0.0-rc.1`，Python 包为 `1.0.0rc1`。40 项本地测试通过。另在 F 盘隔离目录用锁定环境复现真实数据准备和两个基线，300 秒 Robust Z 逐窗预测及评价精确等于归档，首外折六配置策略指标同样一致。
- [统一研究报告](reports/final-research-report.md) · [验收记录](docs/validation-v1.0.0-rc.md) · [最终审核摘要](docs/final-review-summary.md) · [发布候选说明](RELEASE_NOTES_v1.0.0.md)
- 审计提交为 `354a2e5`，工程复现修复为 `5c93ad7`。归档报告和历史回放已向独立目录重建，历史制品保持原位。
- 再次审核时，从项目根目录执行 `uv run --locked python scripts/verify_research.py` 复算现有归档，并遵循 [隔离复现说明](docs/reproducibility.md) 生成单独产物。等待发布者人工核对。

## v0.2.0 Phase 0

- 原 v0.1.0 产物原位保留，冻结引用在 [制品哈希清单](experiments/v0.2.0/baseline-v0.1.0.json)。复用 Python 3.12.14 和 F 盘数据，检查时 F 盘剩余约 377 GiB。
- 重算 153 个事件的严格命中和延迟。84 个命中复现，69 个漏检的主因分别为始终未超阈 44、前序报警延续 24、连续确认不足 1。等权井检出约 16.16%。[报警复核](reports/v0.2.0/alarm-audit.md)
- 后续跨井模型使用 [预冻结协议](experiments/v0.2.0/PROTOCOL.md)。

## v0.2.0 Phase 1–2

- 912 对同井文件的原始读数已经逐秒比较。重叠包含 3,161,039 个去重后的井级物理秒，二者同时有事件标签的重复秒只有 13。[重叠分析](reports/v0.2.0/overlap-analysis.md)
- 四折各 10 口测试井，内层三折。按井和完整序列做隔离检查。[划分清单](experiments/v0.2.0/folds.json)
- 复用 10 个测点窗口特征，并缓存另外 17 个测点。首折六个核心配置和冻结阈值评价已完成，使用运行目录 results/v0.2.0/3a141b78a8ca8cc3。
- Windows 当前环境测试采用独立的项目内临时目录，25 项本地测试通过。

## v0.2.0 核心折外验证

- 四折 24 个核心配置已完成，包括同井组的三个 Robust Z 窗口。300 秒 Robust Z T0 的逐折严格命中为 3/62、22/80、65/269、12/71。
- Robust Z T1 在各折内层均找到可行候选。外层有两折的正常新误报率超过预冻结的 0.3 次/小时，校准约束的跨井迁移需要单独评价。
- 数据和分区缓存已完成，使用 Python 本地环境即可继续执行 `energyintel crosswell ablation` 和 `energyintel crosswell report`。

## v0.2.0 交付

- 48 个折、模型和特征配置及 96 个策略评价已冻结。模型、预测和折内校准保存在 `results/v0.2.0/3a141b78a8ca8cc3/`。
- 300 秒 Robust Z T1 的等权井严格检出为 65.1%，正常占用 2.62%，但预算只在 2/4 外折同时满足。 [研究报告](reports/v0.2.0/research-report.md) · [验收记录](docs/validation-v0.2.0.md)
- 28 项本地测试通过。已做五个真实案例的贡献分析，以及 WELL-00010 的 T3 历史回放，重算分数和报警轨迹与已有折外预测一致。
- 恢复入口见 [中文 README](README.zh-CN.md)。使用已有数据时，`crosswell core` 和 `crosswell ablation` 会重用已完成的配置，`crosswell report` 重建汇总。

## Phase 0 已通过

- 当前分支为 `feature/industrial-anomaly-baseline`，沿用已有本地分支。起点提交为 `29706ff`。
- 实测环境为 AMD Ryzen 9 9955HX3D、32 GiB 物理内存、RTX 5070 Ti Laptop GPU（12,227 MiB 显存）、VS Code 1.149.0、Git 2.56.0.windows.4、uv 0.12.5、CPython 3.12.14 和 PyArrow 26.0.1。检查时 F 盘可用约 382 GiB，C 盘约 10.6 GiB。CUDA 运行时留待深度学习扩展阶段检查。
- 源为 Petrobras 3W Dataset 2.0.0，固定 Git 提交 `bfa7a6480c16fc14c81e64a5139080a1c6b80980`。数据许可 CC BY 4.0，官方工具代码许可 Apache 2.0。 [官方发布说明](https://github.com/petrobras/3W/tree/bfa7a6480c16fc14c81e64a5139080a1c6b80980/dataset) · [官方引用说明](https://github.com/petrobras/3W/blob/bfa7a6480c16fc14c81e64a5139080a1c6b80980/CITATION.md)
- 已核对 5 个 Parquet 文件和 6 份官方元数据的 Git blob 与 SHA-256，样本包含 3 个真实、1 个模拟、1 个人工构造实例。真实样本覆盖 2 口匿名井。 [PyArrow 实读详情](reports/data-feasibility.json)
- `timestamp` 是 Parquet 中的 pandas 时间索引，`class` 和 `state` 的物理类型为 `int16`，传感器列为浮点数。3 个真实样本均观察到 3,600 条空 `class`。样本中的 `102` 由官方配置解析为过渡阶段。
- Windows 默认 SChannel 获取 GitHub 时返回 `SEC_E_NO_CREDENTIALS`。项目只为上述 Git 子进程选择 OpenSSL。样本文件使用 GitHub API 与官方 raw 链接，逐文件验证数据完整性。

## 恢复入口

样本清单为 `data/raw/3w/manifest-sample.json`，完整清单为 `data/raw/3w/manifest.json`。同一目录中保留官方快照，可用 `--archive` 校验和恢复文件。

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
uv sync --locked --python 3.12
uv run --locked energyintel data download --full
```

## Phase 1 和特征准备

- 通过 GitHub 官方固定快照导入全部 2,228 个 Parquet。原始 Parquet 合计 1,873,131,359 字节，共 76,587,318 条观测。已扫描 1,119 个真实、1,089 个模拟、20 个人工实例。按文件名实读共 40 口匿名井。
- 全量数据质量报告见 [data-audit.md](reports/data-audit.md)，逐实例 JSON 在 `reports/data-audit.json`。已执行完整库存 SQL 查询，样本 Notebook 含实读图表和代码输出。
- 真实井划分为训练 24、验证 8、测试 8 口，固定清单在 `data/processed/4d35559712bfbbca/split.json`。六个基线共用此划分，井、实例和输入序列指纹的分区交集均为空。
- Phase 0 本地提交为 `99107a5`。特征准备与 14 项无数据集依赖的测试已通过。

## Phase 2–4 真实实验与交付

- 审计、划分和基线代码提交为 `4fa0bd2`，实验 `14f599e0cf334195` 固定此代码版本。六种 CPU 基线和三个窗口组合均已训练、验证阈值锁定并执行独立真实测试。
- 每个模型的参数、拟合耗时、阈值、逐井指标和事件统计保存在 `results/experiments/` 与 `results/metrics/`。模型和逐窗预测留在 F 盘。汇总见 [研究报告](reports/research-report.md) · [验收记录](docs/validation-v0.1.0.md)。
- 模拟增强等待证明 OLGA 模型与验证、测试井独立所需的来源。当前结果只覆盖 Real Only。轻量深度学习、额外解释性、历史回放和面试手册仍为可选扩展。
- 恢复现有真实实验时，在 `uv sync --locked` 后执行以下命令。已完成的记录会复用。

```powershell
uv run --locked energyintel train --prepared data/processed/4d35559712bfbbca
uv run --locked energyintel evaluate --run results/experiments/14f599e0cf334195
uv run --locked energyintel report --run results/experiments/14f599e0cf334195
```
