# 第 6 步（防过拟合）逻辑回归：只改正则化强度 C（L1；默认 C = 0.01；C 越小 = 正则化越强），其余和第 1、2 步完全相同（全部 33 个特征 × 7 个时间点，saga，最多 1,000 次迭代，random_state 0）
#   "full" = 默认 C = 0.01：原来的预测文件 12-08 被系统清理了，这里按同样的设置重跑一次（结果应和第 2 步记录的 0.0351 一样）
#   只用训练集和 val1，不碰 val2 和测试集 B。用法：python lr_reg.py --vars full,c0003,...
from pathlib import Path as _Path  # 仓库里的相对位置（调参时这里写的是本机临时文件夹的绝对路径）
_TUNE = _Path(__file__).resolve().parents[1]   # scripts/8_tuning
_ROOT = _TUNE.parents[1]   # 项目根目录
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_TUNE / "early" / "features"))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import tab_features as TF  # noqa: E402
import arch6 as A  # noqa: E402
from gold_dl import experiment as ex  # noqa: E402
from gold_dl.evaluation import naive_probs  # noqa: E402
from gold_dl.models import logreg as LR  # noqa: E402

OUT = HERE / "runs_lr"
pa = argparse.ArgumentParser()
pa.add_argument("--vars", required=True)
args = pa.parse_args()
arr, _ = ex.load()
pn, y1 = naive_probs(arr["y_train"]), arr["y_val1"]
Xtr, Xv = TF.tabs(arr, "full")
for var in args.vars.split(","):
    f = OUT / f"logregL1_{var}" / "seed0.json"
    if f.exists():
        continue
    t0 = time.time()
    models, info = LR.fit_heads(Xtr, arr["y_train"], A.LRC[var], "l1")
    lg = LR.predict_logits(models, Xv)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f.with_suffix(".npy"), lg.astype(np.float32))
    rec = {"tag": f"logregL1_{var}", "C": A.LRC[var], "val1_primary": float(ex.primary(lg, y1, pn)), "seconds": time.time() - t0,
           "converged": all(i["converged"] for i in info), "heads": info}
    json.dump(rec, open(f, "w"))
    print(f"[{var}] C = {A.LRC[var]}: 主要指标 {rec['val1_primary']:.4f}；没收敛的头 {sum(not i['converged'] for i in info)} 个；"
          f"迭代 {[i['n_iter'] for i in info]}（{rec['seconds']:.0f}s）", flush=True)
print("lr: all done", flush=True)
