# 缺失模式消融

Robust Z 和 Random Forest 共用四个测试折、300 秒窗口、30 秒步长和 T0。每折用当折训练井选择相应测点，测试缺失分层使用该折 M0 测点。M1 仍可能通过填补特征间接获得缺失模式。M2 的 AP 说明缺失信息可预测标签，也可能反映采集配置、井和事件构成的关联。

| model | mode | average_precision | prevalence | AP_minus_prevalence | macro_ap | strict | events | macro | occupancy | false_per_hour |
|---|---|---|---|---|---|---|---|---|---|---|
| random_forest | M0 | 0.743 | 0.495 | 0.248 | 0.748 | 91 | 482 | 0.221 | 0.498 | 0.300 |
| random_forest | M1 | 0.703 | 0.495 | 0.208 | 0.755 | 86 | 482 | 0.237 | 0.606 | 0.109 |
| random_forest | M2 | 0.670 | 0.495 | 0.175 | 0.595 | 1 | 482 | 0.004 | 0.824 | 0.005 |
| random_forest | M3 | 0.661 | 0.495 | 0.166 | 0.731 | 109 | 482 | 0.422 | 0.518 | 0.200 |
| robust_z | M0 | 0.671 | 0.495 | 0.176 | 0.716 | 102 | 482 | 0.224 | 0.629 | 1.336 |
| robust_z | M1 | 0.670 | 0.495 | 0.175 | 0.715 | 138 | 482 | 0.356 | 0.554 | 2.672 |
| robust_z | M2 | 0.471 | 0.495 | -0.024 | 0.591 | 1 | 482 | 0.004 | 0.992 | 0.000 |
| robust_z | M3 | 0.686 | 0.495 | 0.191 | 0.714 | 74 | 482 | 0.206 | 0.650 | 1.891 |

- above_25，491,173 个窗口，正类 47.5%，折平均 AP 减正类比例 0.265。
- at_most_25，469,740 个窗口，正类 51.6%，折平均 AP 减正类比例 0.142。

事件缺失分层按同一个文件的阳性窗平均缺失率定义。该分层只用于测试后诊断，无阳性可评分窗的事件单列。

| model | mode | slice | events | strict | overlap |
|---|---|---|---|---|---|
| random_forest | M0 | above_25 | 384 | 81 | 222 |
| random_forest | M0 | at_most_25 | 98 | 10 | 83 |
| random_forest | M1 | above_25 | 384 | 74 | 262 |
| random_forest | M1 | at_most_25 | 98 | 12 | 85 |
| random_forest | M2 | above_25 | 384 | 0 | 321 |
| random_forest | M2 | at_most_25 | 98 | 1 | 84 |
| random_forest | M3 | above_25 | 384 | 70 | 265 |
| random_forest | M3 | at_most_25 | 98 | 39 | 72 |
| robust_z | M0 | above_25 | 384 | 84 | 311 |
| robust_z | M0 | at_most_25 | 98 | 18 | 98 |
| robust_z | M1 | above_25 | 384 | 94 | 303 |
| robust_z | M1 | at_most_25 | 98 | 44 | 90 |
| robust_z | M2 | above_25 | 384 | 0 | 384 |
| robust_z | M2 | at_most_25 | 98 | 1 | 92 |
| robust_z | M3 | above_25 | 384 | 69 | 300 |
| robust_z | M3 | at_most_25 | 98 | 5 | 98 |

[按折缺失分层与 Precision、Recall](test-missingness-slices.csv) · [分缺失级别的井指标](well-missingness-slices.csv) · [逐井指标](well-metrics.csv) · [消融图](figures/missingness-ablation.png)
