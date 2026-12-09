# 逻辑回归"15 分钟内取 5 个点"：原来 6 个头里有 1 个到了 1,000 次迭代上限没收敛（2026-12-04 用户要求一直跑到停的规则让它停）
#   这里把上限放到 100,000 次（只改本进程里的 MAX_ITER，不改项目文件），让每个头都跑到收敛（tol 1e-4，和原来一样）
#   其他完全相同（tab_lr_final.py：L1、C = 0.01、saga、random_state 0）；只用训练集和 val1
from pathlib import Path as _Path  # 仓库里的相对位置（调参时这里写的是本机临时文件夹的绝对路径）
_TUNE = _Path(__file__).resolve().parents[1]   # scripts/8_tuning
_ROOT = _TUNE.parents[1]   # 项目根目录
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(_ROOT / "src"))
from gold_dl import experiment as ex
from gold_dl.evaluation import naive_probs
from gold_dl.models import logreg as LR
from gold_dl.models.tabular import make_tabular

HERE = Path(__file__).resolve().parent
OLD = Path(str(_TUNE / "early" / "lookback/runs/logregL1_m15/seed0"))
LR.MAX_ITER["l1"] = 100_000
arr, _ = ex.load()
pn = naive_probs(arr["y_train"])
y1 = arr["y_val1"]
lags = [0, 1, 2, 5, 15]
t0 = time.time()
Xtr = make_tabular(arr["X_all"], arr["end_train"], lags)
Xv = make_tabular(arr["X_all"], arr["end_val1"], lags)
models, info = LR.fit_heads(Xtr, arr["y_train"], 0.01, "l1")
lg = LR.predict_logits(models, Xv)
old = json.load(open(f"{OLD}.json"))
rec = {"tag": "logregL1_m15_converged", "max_iter": 100_000, "val1_primary": float(ex.primary(lg, y1, pn)),
       "old_val1_primary": old["val1_primary"], "heads": info, "old_heads": old["heads"], "seconds": time.time() - t0}
out = HERE / "runs" / "logregL1_m15_converged"
out.mkdir(parents=True, exist_ok=True)
np.save(out / "seed0.npy", lg.astype(np.float32))
json.dump(rec, open(out / "seed0.json", "w"), indent=1)
print(f"逻辑回归 15 分钟内 5 个点，跑到收敛：主要指标 {rec['val1_primary']:.5f}（原来 {old['val1_primary']:.5f}）；"
      f"每个头的迭代次数 {[h['n_iter'] for h in info]}（原来 {[h['n_iter'] for h in old['heads']]}）；"
      f"都收敛了：{all(h['converged'] for h in info)}（{rec['seconds']:.0f}s）", flush=True)
