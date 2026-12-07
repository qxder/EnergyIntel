# EnergyIntel 开发记录

## Phase 0 已通过

- 当前分支为 `feature/industrial-anomaly-baseline`，沿用已有本地分支。起点提交为 `29706ff`。
- 实测环境为 AMD Ryzen 9 9955HX3D、32 GiB 物理内存、RTX 5070 Ti Laptop GPU（12,227 MiB 显存）、VS Code 1.149.0、Git 2.56.0.windows.4、uv 0.12.5、CPython 3.12.14 和 PyArrow 26.0.1。检查时 F 盘可用约 382 GiB，C 盘约 10.6 GiB。CUDA 运行时留待深度学习扩展阶段检查。
- 源为 Petrobras 3W Dataset 2.0.0，固定 Git 提交 `bfa7a6480c16fc14c81e64a5139080a1c6b80980`。数据许可 CC BY 4.0，官方工具代码许可 Apache 2.0。 [官方发布说明](https://github.com/petrobras/3W/tree/bfa7a6480c16fc14c81e64a5139080a1c6b80980/dataset) · [官方引用说明](https://github.com/petrobras/3W/blob/bfa7a6480c16fc14c81e64a5139080a1c6b80980/CITATION.md)
- 已核对 5 个 Parquet 文件和 6 份官方元数据的 Git blob 与 SHA-256，样本包含 3 个真实、1 个模拟、1 个人工构造实例。真实样本覆盖 2 口匿名井。 [PyArrow 实读详情](reports/data-feasibility.json)
- `timestamp` 是 Parquet 中的 pandas 时间索引，`class` 和 `state` 的物理类型为 `int16`，传感器列为浮点数。3 个真实样本均观察到 3,600 条空 `class`。样本中的 `102` 由官方配置解析为过渡阶段。
- Windows 默认 SChannel 获取 GitHub 时返回 `SEC_E_NO_CREDENTIALS`。项目只为上述 Git 子进程选择 OpenSSL。样本文件使用 GitHub API 与官方 raw 链接，逐文件验证数据完整性。

## 恢复入口

数据清单为 `data/raw/3w/manifest-sample.json`，全量下载成功后生成 `data/raw/3w/manifest.json`。尚无真实模型训练、模型产物或独立测试指标。

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
uv sync --locked --python 3.12
uv run --locked energyintel data download --full
```
