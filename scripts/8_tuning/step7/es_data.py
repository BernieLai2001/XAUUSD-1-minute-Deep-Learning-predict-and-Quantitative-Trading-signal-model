# 第 7 步（训练数据量）深度模型：结构、特征、早停全按表 1 默认（和第 3 步 es_arch.py 相同），只把训练集换成最近的一部分（data7.py）
#   早停按 epoch 算：训练样本少了，1 个 epoch 的步数跟着变少；"每 0.11 个 epoch 算一次 val1"、"连续 10 个 epoch 没有新低就停"都按样本数换算（和第 5 步一样的做法）
#   用法：python es_data.py --seed 42 --jobs conv1d:r25,...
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
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import es_runs as ES  # noqa: E402
import lc_runs as LC  # noqa: E402
import arch as A  # noqa: E402
import data7 as D  # noqa: E402
from gold_dl import experiment as ex  # noqa: E402
from gold_dl.evaluation import naive_probs  # noqa: E402

ES.OUT = Path(os.environ.get("STEP7_OUT", HERE / "runs_es"))
LC.lookback = lambda name, var: 60
LC.build = lambda name, var, F: A.build(name, var, F)      # var = r25 等不改结构 → 默认结构
_auc, _prim = LC.dir_auc, ES.ex.primary


def _safe_auc(p, y):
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
pn = naive_probs(arr["y_train"])                            # 朴素基准用全部训练集
N = len(arr["end_train"])
for job in args.jobs.split(","):
    name, var = job.split(":")
    a = D.sub(arr, var) if var in D.FRAC else arr
    n = len(a["end_train"])
    ES.SPE = math.ceil(n / 256)
    ES.EVAL_EVERY = round(100 * n / N)
    print(f"[{name}:{var}] 训练样本 {n:,}：1 个 epoch = {ES.SPE} 步，每 {ES.EVAL_EVERY} 步算一次 val1", flush=True)
    ES.run(a, pn, name, var, args.seed)
print(f"seed {args.seed}: all done", flush=True)
