# 核对"主要指标就是换算过的 loss"：每次重跑每 100 步记下的 loss 和主要指标，算相关系数，并看 loss 最低的那一步是不是主要指标最高的那一步
#   用法：python lc_metric_check.py [模型,模型,...]
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
keep = sys.argv[1].split(",") if len(sys.argv) > 1 else None
runs, pts, worst, same, total = 0, 0, {"val1": 1.0, "train": 1.0}, {"val1": 0, "train": 0}, 0
for f in sorted(glob.glob(str(HERE / "runs" / "*" / "seed*.json"))):
    r = json.load(open(f))
    if keep and r["model"] not in keep:
        continue
    runs += 1
    c = r["curve"]
    pts += len(c["step"])
    for k in ("val1", "train"):
        lo, pr = np.array(c[f"{k}_loss"]), np.array(c[f"{k}_primary"])
        worst[k] = min(worst[k], -np.corrcoef(lo, pr)[0, 1])
        same[k] += int(np.argmin(lo) == np.argmax(pr))
print(f"{runs} 次重跑、每次 {pts // max(runs, 1)} 个左右的记录点（共 {pts} 个）："
      f"val1 上 loss 和主要指标的相关系数最弱也有 {-worst['val1']:.4f}，训练集上 {-worst['train']:.4f}；"
      f"loss 最低那一步 = 主要指标最高那一步：val1 {same['val1']}/{runs} 次，训练集 {same['train']}/{runs} 次")
