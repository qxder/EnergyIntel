# Reproducibility on Windows

Run PowerShell 5.1 or later from the repository root. To start from a separately authorized repository URL or local checkout, set the source and clone into a new directory. The candidate can also be used in place.

```powershell
$source = Read-Host 'Authorized Git URL or local checkout'
git clone $source EnergyIntel
Set-Location EnergyIntel
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
$env:MPLCONFIGDIR = Join-Path $PWD 'data/mpl'
uv sync --locked --python 3.12
```

The lock includes Python 3.12 dependencies. The Windows CPU path was run with Python 3.12.14, uv 0.12.5 and PyArrow 26.0.1. GitHub Actions provisions dependencies on a CPU runner, then runs the test process offline. Linux and macOS full-data training were not run for this candidate.

## Quick start

```powershell
uv run --locked energyintel data download
uv run --locked energyintel data verify-samples --output reports/reproduced/feasibility.json
uv run --locked energyintel data audit --scope sample --output reports/reproduced/data-audit-sample.json
uv run --locked energyintel data sql --audit reports/reproduced/data-audit-sample.json --output reports/reproduced/sql-sample
uv run --locked energyintel data explore --audit reports/reproduced/data-audit-sample.json --output reports/reproduced/sample-figures
uv run --locked --offline pytest -q --basetemp ('data/tests-' + [Guid]::NewGuid().ToString('N')) -p no:cacheprovider
```

This uses five pinned instances. Sample summaries check the data path and tooling. Training on the full fixed well split requires the complete data.

## Baseline reproduction

Skip the download if the complete data are already present. For a new checkout, import the official GitHub snapshot and check every blob against the pinned tree. The data archive is about 2 GB. Store it with the Parquet data on a disk with sufficient capacity. [Pinned upstream source](https://github.com/petrobras/3W/tree/bfa7a6480c16fc14c81e64a5139080a1c6b80980/dataset)

```powershell
New-Item -ItemType Directory -Force data/raw/3w | Out-Null
$archive = 'data/raw/3w/github-snapshot.tar.gz'
curl.exe --fail --location --output $archive https://codeload.github.com/petrobras/3W/tar.gz/bfa7a6480c16fc14c81e64a5139080a1c6b80980
uv run --locked energyintel data download --full --archive $archive
uv run --locked energyintel data audit
uv run --locked energyintel data sql --output reports/reproduced/sql
$prepared = (uv run --locked energyintel data prepare | Select-Object -Last 1) -replace '^Prepared features: ', ''

$run = (uv run --locked energyintel train --prepared $prepared --model robust_z --window 300 |
    Select-Object -Last 1) -replace '^Validation-locked experiment: ', ''
uv run --locked energyintel evaluate --run $run
uv run --locked energyintel report --run $run --output reports/reproduced/baseline
```

Use `energyintel train --prepared $prepared` without model or window filters for all 18 configurations. Use the directory printed by that command with evaluate and report. Preparation and run IDs depend on content, code and, for the release runner, the lock. Use emitted paths even when they differ from archived IDs. Generated run references are relative on the same drive. Only load serialized models from a trusted checkout or your own run.

## Cross-well reproduction

Complete and evaluate at least the 300 s Robust Z and Dummy on the same prepared split before the audit. A full baseline run already meets this prerequisite. The fixed plan and frozen strategy protocol are in [experiments/v0.2.0](../experiments/v0.2.0). Use the dynamically returned baseline ID and a fresh report destination.

```powershell
$null = uv run --locked energyintel train --prepared $prepared --model dummy --window 300
uv run --locked energyintel evaluate --run $run
$baseline = Split-Path -Leaf $run
$out = 'reports/reproduced/v0.2.0'
uv run --locked energyintel crosswell audit --baseline-run $baseline --output $out
uv run --locked energyintel crosswell overlap --baseline-run $baseline --output $out
uv run --locked energyintel crosswell prepare --prepared $prepared --baseline-run $baseline
uv run --locked energyintel crosswell core --prepared $prepared --baseline-run $baseline --fold 1
uv run --locked energyintel crosswell core --prepared $prepared --baseline-run $baseline
uv run --locked energyintel crosswell ablation --prepared $prepared --baseline-run $baseline
uv run --locked energyintel crosswell report --prepared $prepared --baseline-run $baseline --output $out
uv run --locked energyintel crosswell explain --prepared $prepared --baseline-run $baseline --output $out
uv run --locked energyintel crosswell replay --prepared $prepared --baseline-run $baseline --output $out --well WELL-00010 --strategy T3
```

One outer fold is a pilot. Reporting the full study requires all four folds, including ablations. Keep an existing checkout's historical outputs separate. To re-render the archived study with its local artifacts, select `--run results/v0.2.0/3a141b78a8ca8cc3` explicitly and use a copy of the archived report directory as `--output`. The model weights, prepared features, full raw data and per-window predictions stay local.

The historical v0.1.0 acceptance record links to the generated full audit JSON. A clean checkout acquires that file by running `energyintel data audit` on the complete pinned snapshot. The tracked Markdown summary is available immediately. [Audit summary](../reports/data-audit.md)

### Verified isolated run

A separate source snapshot and venv on F were used. Existing official files were linked and read without modifying them. The isolated run regenerated the complete audit and window features, ran DuckDB and fit the 300 s Robust Z and Dummy. Training both, evaluating and regenerating the baseline report took 20.36 s after feature preparation. The representative Robust Z reproduced the exact stored prediction table and all evaluated metrics, including 84/153 strict hits, AP 0.860 and F1 0.830. The six first-fold configurations reproduced all archived policy metrics exactly. The archived full cross-well run took 521.3 s summed across configurations, with 3.69 GiB process peak memory and about 417 MiB of run artifacts plus 451.5 MiB of extended features. [Acceptance record](validation-v1.0.0-rc.md)

### Recompute the historical audit and final figures

The independent verifier requires the original local prediction and data archives. It reads the recorded files without fitting models. Figure 9 uses the historical prediction series. Neither command is required for ordinary testing in a checkout without those artifacts.

```powershell
uv run --locked python scripts/verify_research.py
uv run --locked python scripts/release_figures.py
```
