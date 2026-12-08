# EnergyIntel

EnergyIntel studies offshore well anomalies in public industrial time series. It is an independent learning and research project with no affiliation with Petrobras.

[中文使用说明](README.zh-CN.md) · [Current progress](PROGRESS.md)

## v0.2.0 cross-well study

The retrospective study uses four outer well-group folds and three inner folds, with an audit of the frozen v0.1.0 predictions, missingness ablations and alarm calibration. Run from the repository root with the existing 3W files, v0.1.0 prepared features and historical result cache.

```powershell
uv run --locked energyintel crosswell audit
uv run --locked energyintel crosswell overlap
uv run --locked energyintel crosswell prepare
uv run --locked energyintel crosswell core --fold 1
uv run --locked energyintel crosswell core
uv run --locked energyintel crosswell ablation
uv run --locked energyintel crosswell report
```

[Cross-well report](reports/v0.2.0/research-report.md) · [Validation](docs/validation-v0.2.0.md)

## Reproduce the data check on Windows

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
uv run --locked pytest
```

The downloader uses the tree from Petrobras commit `bfa7a6480c16fc14c81e64a5139080a1c6b80980`. It checks each blob against the tree and records SHA-256 hashes, byte counts and source in local manifests under `data/raw/3w/`. Downloads reuse verified files.

Provide the path printed by `data prepare` to `energyintel train --prepared`. Use the path printed by `train` with `evaluate --run`, `compare --run` and `report --run`. See the [Chinese commands](README.zh-CN.md) and [research report](reports/research-report.md) for the completed real-well experiment.

Petrobras released 3W Dataset 2.0.0 under CC BY 4.0. Cite the 3W Project and Vaz Vargas et al., *Scientific Data* 13, 949 (2026), when using the dataset. Project code is MIT-licensed. [Official release notes](https://github.com/petrobras/3W/tree/bfa7a6480c16fc14c81e64a5139080a1c6b80980/dataset) · [Citation instructions](https://github.com/petrobras/3W/blob/bfa7a6480c16fc14c81e64a5139080a1c6b80980/CITATION.md) · [Data paper](https://doi.org/10.1038/s41597-026-07225-z) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
