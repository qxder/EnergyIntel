# EnergyIntel

EnergyIntel 使用 Petrobras 发布的 3W Dataset 2.0.0 研究海上油井异常检测。这是独立学习与研究项目，与 Petrobras 无官方合作关系。

在 Windows PowerShell 中运行下列命令。uv 环境和缓存保留在项目所在磁盘。

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
uv sync --locked --python 3.12
uv run --locked energyintel data download
uv run --locked energyintel data verify-samples
uv run --locked energyintel data download --full
uv run --locked pytest
```

`data download` 默认获取小样本和官方配置。全量下载使用同一固定提交，重试时复用哈希校验通过的本地文件。下载明细保存在 `data/raw/3w/`，实读记录见 [Phase 0 验证](reports/data-feasibility.json)，阶段状态见 [开发记录](PROGRESS.md)。

原始数据适用 CC BY 4.0，项目原创代码适用 MIT。使用数据时，请引用 Petrobras 3W Project 和 Vaz Vargas 等人的 Scientific Data 论文。 [官方版本及许可](https://github.com/petrobras/3W/tree/bfa7a6480c16fc14c81e64a5139080a1c6b80980/dataset) · [官方引用](https://github.com/petrobras/3W/blob/bfa7a6480c16fc14c81e64a5139080a1c6b80980/CITATION.md) · [数据论文](https://doi.org/10.1038/s41597-026-07225-z)
