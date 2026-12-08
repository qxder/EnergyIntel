# 从一份 Parquet 走到跨井告警

先运行 [Quick Start](reproducibility.md#quick-start)。第一轮只需样本，涉及固定测试井的练习使用准备后的本地记录。每次先预测输出，再运行检查，最后写下分母。

| 步骤 | 为什么、入口及输入输出 | 自己动手与验算 |
|---|---|---|
| 1. Parquet | 按列读文件，减少无关数据。data.py 的 validate_parquet 输入样本路径，输出行数和物理模式。 | 用 PyArrow 只读 WELL-00011 事件 2 的 timestamp 与 class。核对 7,272 行和时间索引。 |
| 2. Pandas 与 NumPy | 表用于对齐列，数组用于快速计算。audit.py 的 variable_summary 输入传感器表，输出有效与缺失计数。 | 用 `to_numpy` 和 `isnan` 算一个测点缺失率，与样本审计核对。 |
| 3. DuckDB 与 SQL | 直接查 Parquet，无需数据库服务。sql.py 的 run_queries 建立视图并输出 CSV。 | 修改 02 SQL 为只计 WELL-00002。对照实例数和观测 21,438 行。 |
| 4. 数据质量 | 先核对来源再解释数字。audit.py 的 scan_instance 输入文件与 Git blob，输出阶段、变量与重复统计。 | 从两个样本计算正常占比，分别用总行数与有标签行数作分母，说明差异。 |
| 5. 滑动窗口 | 传感器异常经常是一段过程。features.py 的 window_features 输入时序和长度，输出每个端点的窗口特征。 | 人工输入 1、2、3、4，三点窗口的均值应是 2、3。 |
| 6. 特征工程 | 用可解释统计量描述形态。window_features 输出均值、方差相关统计、极值、末值、首尾差、缺失比例。 | 删除第二点，比较五秒以内的前填和原始缺失比例，检查比例仍能标记缺失。 |
| 7. 训练测试划分 | 同井观测相关。features.py 的 group_split、assert_isolation 输出并检查三个井集合。 | 读取 split.json，分别与测试井求交，断言均为空。 |
| 8. Robust Z-score | 用正常训练窗建立稳健参考。experiments.py 的 RobustZ.fit 输入数值矩阵，输出中心和尺度。 | 手算 1、2、3 的中位数与 MAD，核对模型中心为 2，修正 MAD 为 1.4826。 |
| 9. Random Forest | 多棵树在抽样特征上产生非线性分数。experiments.py 的 baselines 生成固定模型。 | 把本地练习森林设为三棵，读 `estimators_` 长度，自查为 3。 |
| 10. 模型评分 | 评分排序决定 AP。experiments.py 的 score 和 crosswell.py 的 percentile 输入拟合模型或正常参考，输出排序分数。 | 对正常参考 1、2、3、4，验证原分数 3 映射到 0.75。 |
| 11. 阈值选择 | 只有内验证信息可参与选阈值。crosswell.py 的 calibrate 输出策略参数和预算候选。 | 从 calibration.json 找 T1 的预算与确认窗，对照当前折外层井与内层井无交。 |
| 12. 报警触发 | 连续确认减少单窗触发。crosswell_alarm.py 的 alarm_state 输入评分、断点和阈值，输出状态和边沿。 | 高、高、低、高，K=2，核对只在第二窗触发。 |
| 13. 事件评价 | 事件命中和窗分类用途不同。crosswell.py 的 final_metrics 输出逐文件严格命中和报警时间。 | 用历史 C 类实例找事件开始时是否已有报警，复算严格未命中和 60 秒重叠。 |
| 14. GroupKFold | 让未知井完整留出。crosswell_data.py 的 make_groups 输入真实实例和随机种子，输出成组井列表。 | 自建八井表分四折，每折两个井，校验每口井恰好一次外测。 |
| 15. 嵌套交叉验证 | 调参与评价分开。crosswell.py 的 execute_config 读内层井、外层井与特征，输出冻结策略和外层结果。 | 手画一折的训练、验证、测试箭头，核对什么时候写 calibration.json。 |
| 16. 缺失消融 | 估计采集模式对分数的影响。crosswell.py 的 columns_for 以训练井覆盖确定 M0 至 M3 的输入列。 | 列出 M2 输入，确认都以 `__missing` 结尾，再比较其 AP 与事件检出分母。 |
| 17. 统计区间 | 同井窗口不独立。crosswell_report.py 的 bootstrap 输入逐井指标，输出均值与百分位区间。 | 用两口井 `[0, 1]` 做成组重采样，自查平均 0.5、区间 0 到 1。 |
| 18. 实验复现 | 结果必须能从本地制品重建。scripts/verify_research.py 输入冻结缓存与数据，输出 RC 审计 JSON。 | 先单独跑一个 Robust Z 配置。比对 AP、事件数、阈值和输入哈希，并记录是否用了原模型。 |

进入面试前，建议独立完成步骤 1、3、5、7、8、12、13 和 18，并用自己的代码解释一个漏检原因。项目源码和文档使用了 AI 辅助。实际掌握程度应按自己完成的练习和真实工作内容描述。
