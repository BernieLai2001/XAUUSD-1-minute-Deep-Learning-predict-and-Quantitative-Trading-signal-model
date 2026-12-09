# 第 6 步（防过拟合）深度模型（由 step3/es_arch.py 改来，结构用 arch6.py）。原说明：第 3 步深度模型：早停和第 1、2 步完全相同（learning_curve/es_runs.py 的 run，P = 10 个 epoch）
#   输入 = 表 1 的默认（Conv1D、LSTM 60 分钟；浅层神经网络 7 个时间点；全部 33 个特征），只改结构（arch.py）
#   基准直接用第 1 步的 runs_es/conv1d_60、lstm_60、mlp_l7。用法：python es_arch.py --seed 42 --jobs conv1d:f16,...
from pathlib import Path as _Path  # 仓库里的相对位置（调参时这里写的是本机临时文件夹的绝对路径）
_TUNE = _Path(__file__).resolve().parents[1]   # scripts/8_tuning
_ROOT = _TUNE.parents[1]   # 项目根目录
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(HERE.parent / "learning_curve"))
sys.path.insert(0, str(HERE))
import es_runs as ES  # noqa: E402
import lc_runs as LC  # noqa: E402
import arch6 as A  # noqa: E402
from gold_dl import experiment as ex  # noqa: E402
from gold_dl.evaluation import naive_probs  # noqa: E402

ES.OUT = Path(os.environ.get("STEP6_OUT", HERE / "runs_es"))
LC.lookback = lambda name, var: 60
LC.build = lambda name, var, F: A.build(name, var, F)
# 训练发散、预测太极端（算不出方向 AUC）或变成 NaN 时：这一步的 loss、方向 AUC、主要指标都记成 NaN（NaN 不会被当成"新低"），早停照常选 NaN 之前 val1 loss 最低的那一步
#   （2026-12-07 加：浅层神经网络 2 层的种子 43、44 训练发散，原来在算方向 AUC 时报错退出）
import numpy as np  # noqa: E402
_auc, _prim = LC.dir_auc, ES.ex.primary


def _safe_auc(p, y):
    """预测太极端时，止盈、止损两类的概率都会小到变成 0，0/0 算不出方向 AUC：这一步记成 NaN"""
    with np.errstate(invalid="ignore", divide="ignore"):
        r = p[..., 0] / (p[..., 0] + p[..., 1])
    return _auc(p, y) if np.isfinite(p).all() and np.isfinite(r).all() else float("nan")


LC.dir_auc = _safe_auc
ES.ex.primary = lambda lg, y, pn: _prim(lg, y, pn) if np.isfinite(lg).all() else float("nan")
pa = argparse.ArgumentParser()
pa.add_argument("--seed", type=int, required=True)
pa.add_argument("--jobs", required=True)
args = pa.parse_args()
arr, _ = ex.load()
pn = naive_probs(arr["y_train"])
for job in args.jobs.split(","):
    name, var = job.split(":")
    ES.run(arr, pn, name, var, args.seed)
print(f"seed {args.seed}: all done", flush=True)
