# 第 7 步（训练数据量）LightGBM：参数、特征、停的规则全按表 1 默认（直接用第 6 步 lgbm_reg.py 的 run），只把训练集换成最近的一部分
#   朴素基准用全部训练集。用法：python lgbm_data.py --vars r25,r50,r75
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "step6"))
sys.path.insert(0, str(HERE))
import lgbm_reg as LG  # noqa: E402
import arch6 as A6  # noqa: E402
import data7 as D  # noqa: E402
from gold_dl import experiment as ex  # noqa: E402
from gold_dl.config import path  # noqa: E402
from gold_dl.evaluation import naive_probs  # noqa: E402

LG.OUT = HERE / "runs_lgbm"
pa = argparse.ArgumentParser()
pa.add_argument("--vars", required=True)
args = pa.parse_args()
arr, _ = ex.load()
pn = naive_probs(arr["y_train"])
params = [json.loads(l) for l in open(path("results", "m4") / "runs.jsonl")
          if '"model": "lgbm"' in l and '"stage": "final"' in l][0]["params"]
for var in args.vars.split(","):
    A6.LGBM[var] = {}                                       # 参数不改
    for s in (42, 43, 44):
        LG.run(D.sub(arr, var), pn, params, var, s)
print("lgbm: all done", flush=True)
