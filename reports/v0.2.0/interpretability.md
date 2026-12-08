# 冻结模型的可解释性回顾

Robust Z 的贡献信息来自构成 Top 10% 平均分的输入偏差，下表记录对应折外模型在原标注起点后的第一个可评分窗。Random Forest 使用拟合树的杂质下降，HistGradientBoosting 使用每个外层测试折中固定抽取的 1,500 个有标签窗和两次特征置换，记录 AP 降幅。任何重要性都不代表故障根因，相关特征可能分担重要性。

| 井 | 事件 | 原报警 | 领先特征 | 在该窗异常评分中的份额 |
|---|---:|---|---|---:|
| WELL-00010 | 4 | hit | T-TPT__delta | 31.1% |
| WELL-00001 | 1 | miss | P-MON-CKP__delta | 33.6% |
| WELL-00024 | 7 | miss | P-MON-CKP__delta | 95.0% |
| WELL-00020 | 5 | hit | P-MON-CKP__delta | 53.9% |
| WELL-00010 | 2 | carried | T-TPT__delta | 31.7% |

[逐折机制与数值](feature-importance.csv) · [真实病例图](research-report.md#典型案例)
