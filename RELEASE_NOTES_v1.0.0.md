# EnergyIntel v1.0.0 Research Release

Independent and reproducible research on cross-well anomaly detection using the Petrobras 3W Dataset.

## Findings

- The pinned Petrobras 3W 2.0.0 snapshot contains 2,228 Parquet files, 76,587,318 observations and 40 anonymized real wells. The models used real instances.
- In the original eight-well test, 300-second Robust Z yielded AP 0.860, F1 0.830 and 84/153 strict event hits. One well accounted for 83 of those hits. A separate 60-second alarm-overlap definition counted 108/153 events on the same scores.
- The retrospective grouped study used four outer folds and three inner folds. It covered 48 configurations and 96 policy evaluations over shared folds. In the same-score 300-second Robust Z comparison, T1 increased mean strict detection across 33 eligible wells from 22.4% to 65.1% and reduced normal-window alarm occupancy from 62.9% to 2.6%.
- The missingness-only Random Forest produced AP 0.670 and detected 1/482 events with a strict new trigger.

## Reproducibility and scope

- All 40 local CPU tests passed. A separate locked Windows environment reproduced the exact representative baseline predictions and the policy metrics for all six core configurations in the first outer fold.
- The research package contains the integrated report, nine PNG/SVG figure pairs, the evaluation protocol, SQL examples and historical replay. The earlier reports and experimental configurations remain available.
- **T1 produced 0.515 new alarms per normal hour**, above the 0.3/h research limit. Only **2/4** outer folds met both the new-alarm and normal-occupancy budgets. The results apply to retrospective evaluation on this public snapshot. Simulation augmentation was not performed. External oilfield generalization and production readiness remain unverified.

Original project code uses MIT. The Petrobras 3W data and attributed data-derived charts and tables use CC BY 4.0. [Data paper](https://doi.org/10.1038/s41597-026-07225-z) · [Integrated report](https://github.com/qxder/EnergyIntel/blob/v1.0.0/reports/final-research-report.md) · [Reproduction guide](https://github.com/qxder/EnergyIntel/blob/v1.0.0/docs/reproducibility.md) · [Attribution](https://github.com/qxder/EnergyIntel/blob/v1.0.0/NOTICE)
