# 第 7 步（训练数据量）逻辑回归：L1、C = 0.01、最多 1,000 次迭代（表 1 默认），只把训练集换成最近的一部分；默认（全部训练集）用第 6 步重跑的那次
#   朴素基准用全部训练集。用法：python lr_data.py --vars r25,r50,r75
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
import data7 as D  # noqa: E402
from gold_dl import experiment as ex  # noqa: E402
from gold_dl.evaluation import naive_probs  # noqa: E402
from gold_dl.models import logreg as LR  # noqa: E402

OUT = HERE / "runs_lr"
pa = argparse.ArgumentParser()
pa.add_argument("--vars", required=True)
args = pa.parse_args()
arr, _ = ex.load()
pn, y1 = naive_probs(arr["y_train"]), arr["y_val1"]
for var in args.vars.split(","):
    f = OUT / f"logregL1_{var}" / "seed0.json"
    if f.exists():
        continue
    a = D.sub(arr, var)
    Xtr, Xv = TF.tabs(a, "full")
    t0 = time.time()
    models, info = LR.fit_heads(Xtr, a["y_train"], 0.01, "l1")
    lg = LR.predict_logits(models, Xv)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f.with_suffix(".npy"), lg.astype(np.float32))
    rec = {"tag": f"logregL1_{var}", "n_train": int(len(a["end_train"])), "val1_primary": float(ex.primary(lg, y1, pn)),
           "seconds": time.time() - t0, "converged": all(i["converged"] for i in info), "heads": info}
    json.dump(rec, open(f, "w"))
    print(f"[{var}] 训练样本 {rec['n_train']:,}：主要指标 {rec['val1_primary']:.4f}；没收敛的头 {sum(not i['converged'] for i in info)} 个；"
          f"迭代 {[i['n_iter'] for i in info]}（{rec['seconds']:.0f}s）", flush=True)
print("lr: all done", flush=True)
