# M5 调参（第 1–8 步，2026-12-03 至 12-09）

5 个模型（逻辑回归、LightGBM、Conv1D、单层 LSTM、浅层神经网络 4.8），每一步只改一项，其余用表 1 的默认值，3 个种子。
只用训练集和 val1（val2、测试集 A/B 不参与任何选择）。早停：每 100 步在 val1 上算一次 loss，连续 10 个 epoch 没有新低就停。
判断规则：主要指标比默认高 0.0010 以上且 3 个种子都高于默认的平均 = 更好；方向 AUC 按交易日重抽样的 95% 区间整条在 0.5 右边 = 能预测方向。

| 文件夹 | 内容 |
|---|---|
| `early/` | 12-03 至 04 的早期程序：`lookback/deep_lookback.py`（回看窗口）、`zoo/model_zoo.py`（浅层神经网络等结构）、`zoo/zoo_report.py`（两条判断规则）、`features/`（第 2 步的特征分组） |
| `learning_curve/` | 早停训练 `es_runs.py`（所有深度模型共用）、`lc_runs.py`、LightGBM 的 learning curve |
| `step1/` | 用过去哪些分钟 |
| `step2/` | 特征（去掉一组 / 加 7 个长历史特征） |
| `step3/` | 模型设置（`arch.py`：卷积核、单元数、层数；LightGBM 叶子数、深度、每片叶子最少样本） |
| `step5/` | 批量（第 4 步学习率按用户决定跳过） |
| `step6/` | 防过拟合（L2、dropout、输入噪声；LightGBM 特征/样本比例、L2；逻辑回归 C） |
| `step7/` | 训练数据量（只用最近 25% / 50% / 75%） |
| `step8/` | 提高参数量：`bench.py` 本机测速，`cbl_params.py` CNN-BiLSTM 参数量；`h200/` 在学校 cluster 的 H200 上运行的程序包（打包时另加 `src/gold_dl`、`config.yaml` 和只含训练集 + val1 的数据） |

结果汇总和图在 `results/m5/tuning/`。每次训练的记录（`runs*/`）和预测（`*.npz`）太大，留在本地，不提交。
运行：各步骤文件夹里的 `run_all.sh`（用 `PY=python 的路径` 指定 Python）；程序里的路径都相对本文件夹和项目根目录。
