# 第 2 步（特征）深度模型：早停规则和第 1 步完全相同（直接调用 learning_curve/es_runs.py 的 run，P = 10 个 epoch，100 个 epoch 安全上限）
#   只改输入的特征（features/common.py 的 variant_X：每次去掉一组 / 加 7 个长历史特征），其他都是表 1 的默认：
#     Conv1D、单层 LSTM 60 分钟；浅层神经网络 7 个时间点（加长历史 = 只在当前这一分钟多 7 个数，和 LightGBM 相同）
#   基准（全部 33 个特征）直接用第 1 步的 runs_es/conv1d_60、lstm_60、mlp_l7（同一套代码、同样的种子）
#   只用训练集和 val1；不改项目文件。用法：python es_feat.py --seed 42 --jobs conv1d:drop_time,...
from pathlib import Path as _Path  # 仓库里的相对位置（调参时这里写的是本机临时文件夹的绝对路径）
_TUNE = _Path(__file__).resolve().parents[1]   # scripts/8_tuning
_ROOT = _TUNE.parents[1]   # 项目根目录
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LCD = HERE.parent / "learning_curve"
FEAT = Path(str(_TUNE / "early" / "features"))
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(LCD))
import es_runs as ES  # noqa: E402
import lc_runs as LC  # noqa: E402
sys.path.insert(0, str(FEAT))
import common as C  # noqa: E402
import deep_features as DF  # noqa: E402
from gold_dl import experiment as ex  # noqa: E402
from gold_dl.evaluation import naive_probs  # noqa: E402

ES.OUT = Path(os.environ.get("STEP2_OUT", HERE / "runs_es"))
LC.lookback = lambda name, var: 60
_nlong = {}
LC.build = lambda name, var, F: DF.build(name, F, _nlong[var])

pa = argparse.ArgumentParser()
pa.add_argument("--seed", type=int, required=True)
pa.add_argument("--jobs", required=True)
args = pa.parse_args()
arr, _ = ex.load()
pn = naive_probs(arr["y_train"])
for job in args.jobs.split(","):
    name, var = job.split(":")
    X, nl = C.variant_X(arr, var)
    _nlong[var] = nl
    ES.run({**arr, "X_all": X}, pn, name, var, args.seed)
print(f"seed {args.seed}: all done", flush=True)
