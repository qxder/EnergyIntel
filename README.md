# EnergyIntel

Cross-well generalization and alarm calibration for offshore well anomaly detection using the public Petrobras 3W Dataset.

[中文 README](README.zh-CN.md) · [Final study](reports/final-research-report.md) · [Independent review](docs/final-review-summary.md)

**Research release candidate 1.0.0-rc.1.** On the original eight-well test set, 300-second Robust Z reached AP **0.860**, yet **83 of 84** strict event detections came from one well. The retrospective study evaluated 40 wells across four outer folds. For the same held-out scores, T1 raised mean well-level detection from **22.4% to 65.1%** and reduced normal-window alarm occupancy from **62.9% to 2.6%**. Its **0.515 new alarms per normal hour** exceeded the **0.3/h** research budget. Only **2/4** outer folds met both budgets.

![Held-out strict event detection by well, with event denominators](reports/release-figures/05-well-detection.png)

## Research questions

- How much of the observed failure comes from cross-well score distribution, threshold choice or persistent alarms?
- How much ranking signal is present in missingness alone?
- Can validation-only calibration improve event detection at a tolerable alarm burden?

## Data and evaluation

Petrobras 3W 2.0.0 is pinned at `bfa7a6480c16fc14c81e64a5139080a1c6b80980`. The snapshot contains 2,228 Parquet files and 76,587,318 observations, with 40 real anonymized wells. Models used real instances. The pipeline verifies file hashes, builds causal features, groups by well, calibrates from inner validation scores and computes held-out window, event and alarm-burden metrics. [Upstream snapshot](https://github.com/petrobras/3W/tree/bfa7a6480c16fc14c81e64a5139080a1c6b80980/dataset) · [Protocol](docs/evaluation-protocol.md) · [Methodology audit](docs/methodology-audit.md)

| Verified finding | Result |
|---|---|
| Fixed-split baseline | Robust Z, 300 s, AP 0.860, F1 0.830, 84/153 strict events |
| Original missed events | 44 never reached threshold, 24 carried an earlier alarm, 1 failed confirmation |
| Retrospective study | 48 configurations and 96 policy evaluations over shared group folds |
| Same-score calibration | T0 102/482 strict event hits, T1 176/482. The well-level averages use 33 eligible wells. |
| Missingness-only random forest | AP 0.670, 1/482 strict hits |

## Quick start on Windows

Run from an authorized clone or local checkout.

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
uv sync --locked --python 3.12
uv run --locked energyintel data download
uv run --locked energyintel data verify-samples --output reports/reproduced/feasibility.json
uv run --locked energyintel data audit --scope sample --output reports/reproduced/data-audit-sample.json
uv run --locked energyintel data sql --audit reports/reproduced/data-audit-sample.json --output reports/reproduced/sql-sample
```

Use `data download --full` or the [official archive workflow](docs/reproducibility.md#baseline-reproduction) for training. The reproduction guide shows the commands for preparation, baseline training, evaluation, four-fold research and report generation. [Reproduce the study](docs/reproducibility.md) · [SQL queries](sql/README.zh-CN.md)

With the original local archive, run a sensor-only replay and direct the output to a separate folder. [Replay figure](reports/v0.2.0/figures/replay-WELL-00010_20171218180131-T3.png)

```powershell
uv run --locked energyintel crosswell replay --run results/v0.2.0/3a141b78a8ca8cc3 --instance dataset/2/WELL-00010_20171218180131.parquet --strategy T3 --output reports/reproduced/replay
```

## Repository map

| Directory | Content |
|---|---|
| `src/energyintel/` | Ingestion, features, fitting, calibration and replay |
| `configs/`, `experiments/` | Preserved baseline and cross-well protocols |
| `reports/`, `notebooks/` | Historical results, release figures and executed EDA |
| `sql/`, `tests/`, `docs/` | Query examples, offline tests and learning guides |

## Scope, citation and licensing

This independent study uses one public dataset retrospectively. External oilfield validation, production deployment and simulation augmentation remain unverified. An alarm is an observation of a recorded trajectory. Novel fault forecasting was outside the evaluation.

Cite EnergyIntel, Petrobras 3W and the data paper. Original project code uses MIT. The original dataset and the data-derived charts and tables are attributed under CC BY 4.0. [Citation metadata](CITATION.cff) · [Petrobras data paper](https://doi.org/10.1038/s41597-026-07225-z) · [License](LICENSE) · [Attribution](NOTICE)
