# EnergyIntel

EnergyIntel 使用 Petrobras 发布的 3W Dataset 2.0.0 研究海上油井异常检测。这是独立学习与研究项目，与 Petrobras 无官方合作关系。

## v0.2.0 跨井泛化

使用既有 v0.1.0 制品，从仓库根目录执行。首折通过后可运行全体外折，已验证的配置会复用。

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
uv sync --locked --python 3.12
uv run --locked energyintel crosswell audit
uv run --locked energyintel crosswell overlap
uv run --locked energyintel crosswell prepare
uv run --locked energyintel crosswell core --fold 1
uv run --locked energyintel crosswell core
uv run --locked energyintel crosswell ablation
uv run --locked energyintel crosswell report
uv run --locked energyintel crosswell explain
uv run --locked energyintel crosswell replay --well WELL-00010 --strategy T3
```

[v0.2.0 验收](docs/validation-v0.2.0.md) · [跨井研究](reports/v0.2.0/research-report.md) · [冻结协议](experiments/v0.2.0/PROTOCOL.md) · [面试练习](docs/interview-guide.zh-CN.md)

## v0.1.0 基线复现

在 Windows PowerShell 中运行下列命令。uv 环境和缓存保留在项目所在磁盘。

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
uv sync --locked --python 3.12
uv run --locked energyintel data download
uv run --locked energyintel data verify-samples
uv run --locked energyintel data download --full
uv run --locked energyintel data audit
uv run --locked energyintel data explore
uv run --locked energyintel data sql
uv run --locked energyintel data prepare
uv run --locked pytest --basetemp data/test-tmp -p no:cacheprovider
```

`data download` 默认获取小样本和官方配置。全量下载使用同一固定提交，重试时复用哈希校验通过的本地文件。下载明细保存在 `data/raw/3w/`，实读记录见 [Phase 0 验证](reports/data-feasibility.json)，阶段状态见 [开发记录](PROGRESS.md)。

单文件下载较慢时，可将官方 GitHub 固定提交快照保存到 F 盘，再使用 `data download --full --archive <快照路径>`。导入按固定 Git 树校验，范围包含数据与必要元数据。 [官方固定快照](https://codeload.github.com/petrobras/3W/tar.gz/bfa7a6480c16fc14c81e64a5139080a1c6b80980)

## 真实油井实验

将 `data prepare` 输出的目录传给训练命令。现有运行的特征目录如下。按模型或窗口继续训练时，可指定 `--model` 或 `--window`。实验 ID 内已有完成记录会被复用。

```powershell
$prepared = 'data/processed/4d35559712bfbbca'
uv run --locked energyintel train --prepared $prepared
```

将训练输出的目录设置为 `$run`。训练阶段在独立验证井确定阈值和报警连续窗口数，评估阶段读取测试井特征。

```powershell
$run = 'results/experiments/14f599e0cf334195'
uv run --locked energyintel evaluate --run $run
uv run --locked energyintel compare --run $run
uv run --locked energyintel report --run $run
```

研究结果、SQL 和独立练习见 [验收记录](docs/validation-v0.1.0.md) · [研究报告](reports/research-report.md) · [SQL 指南](sql/README.zh-CN.md) · [学习手册](docs/learning-guide.zh-CN.md)。

原始数据适用 CC BY 4.0，项目原创代码适用 MIT。使用数据时，请引用 Petrobras 3W Project 和 Vaz Vargas 等人的 Scientific Data 论文。 [官方版本及许可](https://github.com/petrobras/3W/tree/bfa7a6480c16fc14c81e64a5139080a1c6b80980/dataset) · [官方引用](https://github.com/petrobras/3W/blob/bfa7a6480c16fc14c81e64a5139080a1c6b80980/CITATION.md) · [数据论文](https://doi.org/10.1038/s41597-026-07225-z)
