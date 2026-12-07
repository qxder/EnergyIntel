# EnergyIntel 学习手册

当前代码可以复现官方数据获取、PyArrow 文件读取、数据质量分析与 DuckDB 查询。以下练习使用已经验证的官方样本。

| 知识点 | 项目中的作用 | 练习与自查 |
|---|---|---|
| Parquet 与 PyArrow | Parquet 按列物理存储，可先读 schema 或只读目标列。 [data.py](../src/energyintel/data.py) | 对事件 2 的文件使用 `pq.ParquetFile`，先读 schema，再只读 `class` 与 `timestamp`。核对 7,272 行以及物理时间类型。 |
| Pandas 时序 | 按时间排序，区分重复行与 1 秒以外的间隔。 [audit.py](../src/energyintel/audit.py) | 对一个实例计算 `timestamp.diff().dt.total_seconds()`。核对样本审计的间隔和重复行。 |
| NumPy 与缺失值 | `to_numpy(na_value=np.nan)` 统一数值数组，`isnan` 和 `isinf` 分别计数。 [audit.py](../src/energyintel/audit.py) | 计算一列缺失率，复核同路径的审计计数与分母。 |
| SQL 与数据粒度 | 实例是一行文件记录，传感器观测是一行时间记录。 [SQL 查询](../sql/README.zh-CN.md) | 用 `GROUP BY` 写事件计数，用 `JOIN` 加入事件名。检查 `01_event_counts.csv`。 |
| 滑动窗口与因果性 | 在线检测只能使用当前及以前的数据。 | 从一个文件选取连续的 4 个时间点，用窗口 3 手算前两个完整窗口均值。检查窗口结束时间分别是第 3、4 个时间点。 |
| 训练、验证、测试 | 模型参数、阈值和最终评估分别依赖三份独立井数据。 | 用纸笔为三份集合列出井 ID，验证所有交集为空，再讨论重复文件如何破坏独立性。 |
| 类别不平衡和告警 | 异常窗口稀少时，准确率可能由正常窗口主导。 | 给以下练习的混淆矩阵算 Precision、Recall、F1 和每小时误报。 |
| Git 和复现 | 固定上游提交、版本与哈希为数据溯源提供依据。 [验证记录](../reports/data-feasibility.json) | 比较样本文件的 SHA-256 与下载清单，并用 `git log --oneline` 找到验证代码提交。 |
| 特征工程与泄漏 | 从窗口末端和历史测量构造 7 组数值特征。 [features.py](../src/energyintel/features.py) | 修改单体测试中未来的一条观测，核对同一早期窗口的所有特征不变。修改 test 井 ID 为 train 井 ID，确认自动检查报错。 |
| Logistic Regression | 对标准化输入学习线性的对数几率。 [experiments.py](../src/energyintel/experiments.py) | 从处理后的训练集抽取少量有标签记录并独立拟合。检查 `coef_` 的长度与特征数一致，检查预处理器只拟合了训练井。 |
| Random Forest | 通过不同样本与特征子集生长多个分类树，再合并预测。 [experiments.py](../src/energyintel/experiments.py) | 训练小规模森林，检查 `len(model.estimators_)` 等于所设树数，记录验证 AP。 |
| Isolation Forest | 学习正常窗口在特征空间的随机隔离路径，用异常分数排序。 [experiments.py](../src/energyintel/experiments.py) | 在少量正常训练窗口拟合，比较正常与异常验证窗口的分数分布。核对分数方向为越大越异常。 |
| Precision、Recall、F1 和 PR-AUC | 分别回答报警可信度、已知异常覆盖和排序能力。 [evaluation.py](../src/energyintel/evaluation.py) | 使用输出的混淆矩阵复算 F1。用阈值列表算 PR 曲线，比较积分 PR-AUC 与平均精确率。 |

## 独立练习

1. 读取真实事件 2 文件，统计 `class` 的值与空标签。用官方配置解释 102。
2. 在 DuckDB 中统计每个事件的实例数量，并用第二次查询加入这个事件的正常阶段观测数量。找出同一文件计入实例与观测的区别。
3. 从同一真实文件提取四个连续的有限压力值，手算三点窗口均值。对出现断点的序列重新开始。
4. 在纸上定义一个压力异常规则，并说明应通过哪个集合选择阈值。假设在验证集固定阈值后，测试得到 TP=8、FP=4、FN=2、TN=86，另记录正常观测 2 小时内四次独立误报，计算窗口指标和事件误报率。
5. 比较 Logistic Regression 的线性评分、Random Forest 的多个树投票以及 Isolation Forest 对孤立样本的评分。写出三者分别使用哪些训练标签，以及训练填充值或阈值由哪个集合提供。使用固定分区按井独立复现。
6. 独立训练逻辑回归。读取准备目录中 `train-60.parquet` 与 `validation-60.parquet`，用 `split.json` 的 `feature_columns` 取特征，过滤 `label < 0`，从训练部分固定随机种子抽 10,000 窗口。使用中位数填补、标准化与 Logistic Regression 的 Pipeline，在验证集输出 AP。

## 参考答案

1. 事件 2 的样本有 2,159 条正常、1,513 条过渡和 3,600 条空 `class`。102 来自事件标签与过渡偏移之和。
2. 文件计数用实例表。逐点计数用观测表，按 `class` 映射后再与实例关联。事件 2 的文件有正常阶段。
3. 依次使用 `(x1+x2+x3)/3`、`(x2+x3+x4)/3`。Pandas 对照可用 `rolling(3, min_periods=3).mean()` 处理单个连续段。
4. 阈值在验证集确定。Precision 为 8/12，Recall 为 8/10，F1 为 16/22，每小时误报次数为 4/2。应用时需要定义何时多个超阈窗口属于同一次报警。PR-AUC 要使用多阈值下的模型评分，无法由单个混淆矩阵得出。
5. Logistic Regression 和 Random Forest 使用训练井的二元标签。正常样本训练的 Isolation Forest 可以使用标签筛选训练数据，评分器不拟合异常类别标签。填补规则在训练井拟合，报警阈值在验证井确定。
6. `X_train` 和 `X_validation` 按相同列排序，`set(train.well) & set(validation.well)` 为空。用 `pipeline.fit(X_train, y_train)` 和 `predict_proba(X_validation)[:, 1]`，再将分数传给 `average_precision_score`。10,000 窗口的成绩可以与报告中的大样本结果比较，差异来自拟合样本与参数。
