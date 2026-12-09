# 第 5 步（批量）深度模型：只改训练时每批多少个样本（默认 256），其余全按表 1 默认（结构 = arch.py 的默认，全部 33 个特征，Conv1D、LSTM 60 分钟，浅层神经网络 7 个时间点，Adam 1e-3）
#   早停规则按 epoch 算，和前几步一样：每 0.11 个 epoch 在 val1 上算一次（批量 256 时 = 每 100 步），连续 10 个 epoch 没有创新低就停，用 val1 loss 最低的一步；安全上限 100 个 epoch
#   批量变了，1 个 epoch 的步数跟着变（训练集样本数 ÷ 批量，向上取整），所以"每多少步算一次"和"10 个 epoch 是多少步"都按批量换算
#   基准直接用第 1 步的 runs_es/conv1d_60、lstm_60、mlp_l7。只用训练集和 val1，不碰 val2 和测试集 B；不改项目文件
#   用法：python es_batch.py --seed 42 --jobs conv1d:b64,...
from pathlib import Path as _Path  # 仓库里的相对位置（调参时这里写的是本机临时文件夹的绝对路径）
_TUNE = _Path(__file__).resolve().parents[1]   # scripts/8_tuning
_ROOT = _TUNE.parents[1]   # 项目根目录
import argparse
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(HERE.parent / "learning_curve"))
sys.path.insert(0, str(HERE.parent / "step3"))
import numpy as np  # noqa: E402
import es_runs as ES  # noqa: E402
import lc_runs as LC  # noqa: E402
import arch as A  # noqa: E402
import gold_dl.data_pipeline as DP  # noqa: E402
from gold_dl import experiment as ex  # noqa: E402
from gold_dl.evaluation import naive_probs  # noqa: E402

ES.OUT = Path(os.environ.get("STEP5_OUT", HERE / "runs_es"))
LC.lookback = lambda name, var: 60
LC.build = lambda name, var, F: A.build(name, var, F)      # var = b64 等不改结构 → 默认结构
_auc, _prim = LC.dir_auc, ES.ex.primary


def _safe_auc(p, y):
    with np.errstate(invalid="ignore", divide="ignore"):
        r = p[..., 0] / (p[..., 0] + p[..., 1])
    return _auc(p, y) if np.isfinite(p).all() and np.isfinite(r).all() else float("nan")


LC.dir_auc = _safe_auc
ES.ex.primary = lambda lg, y, pn: _prim(lg, y, pn) if np.isfinite(lg).all() else float("nan")
_mk = DP.make_dataset
BATCH = {"current": 256}


def make_dataset(arr, split, batch=None, **kw):
    """训练集用这一次的批量；算 loss 用的训练集抽样和 val1 仍按 1024 一批（只影响速度，不影响结果）"""
    return _mk(arr, split, batch=batch if batch is not None else BATCH["current"], **kw)


DP.make_dataset = make_dataset
pa = argparse.ArgumentParser()
pa.add_argument("--seed", type=int, required=True)
pa.add_argument("--jobs", required=True)
args = pa.parse_args()
arr, _ = ex.load()
pn = naive_probs(arr["y_train"])
N = len(arr["end_train"])
assert math.ceil(N / 256) == 905
for job in args.jobs.split(","):
    name, var = job.split(":")
    b = int(var[1:])
    BATCH["current"] = b
    ES.SPE = math.ceil(N / b)
    ES.EVAL_EVERY = round(100 * 256 / b)
    print(f"[{name}:{var}] 批量 {b}：1 个 epoch = {ES.SPE} 步，每 {ES.EVAL_EVERY} 步算一次 val1", flush=True)
    ES.run(arr, pn, name, var, args.seed)
print(f"seed {args.seed}: all done", flush=True)
