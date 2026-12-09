# 特征测试（逻辑回归、LightGBM，2026-12-04）：每次去掉一组特征（7 组）/ 加 7 个长历史特征
#   只用训练集和 val1，不碰 val2 和测试集 B；不改项目文件，结果存在本文件夹 runs/
#   输入都是 7 个时间点（第 t、t−1、t−2、t−5、t−15、t−30、t−59 分钟，现在的设置）：
#     去掉一组 = 7 个时间点都少这几列；加长历史 = 只在当前这一分钟多 7 个数（和 12-01 LightGBM 那次相同）
#   逻辑回归：现在的设置（M4 最终：L1、C = 0.01）；没有随机性，跑 1 次。full = 全部特征重跑一次，核对能不能重现 M4 的 0.0351
#   LightGBM：M4 最终参数，按 val1 早停，6 个线程（和 lookback/tab_lookback.py 的基准 lgbm_l7 相同），种子 42 / 43 / 44
#   用法：python tab_features.py --what lgbm --vars drop_time,long7,...
#         python tab_features.py --what lr --vars full,drop_time,...
from pathlib import Path as _Path  # 仓库里的相对位置（调参时这里写的是本机临时文件夹的绝对路径）
_TUNE = _Path(__file__).resolve().parents[2]   # scripts/8_tuning
_ROOT = _TUNE.parents[1]   # 项目根目录
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(HERE))
import common as C
from gold_dl import experiment as ex
from gold_dl.config import path
from gold_dl.evaluation import naive_probs
from gold_dl.models.tabular import make_tabular

OUT = HERE / "runs"


def tabs(arr, var):
    if var == "long7":
        F = C.long_feats(arr)
        return [np.hstack([make_tabular(arr["X_all"], arr[e], C.LAGS7), F[arr[e]]]) for e in ("end_train", "end_val1")]
    X, _ = C.variant_X(arr, var)
    return [make_tabular(X, arr[e], C.LAGS7) for e in ("end_train", "end_val1")]


def save(tag, seed, lg, y1, pn, t0, extra):
    f = OUT / tag / f"seed{seed}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    rec = {"tag": tag, "seed": seed, "val1_primary": float(ex.primary(lg, y1, pn)), "seconds": time.time() - t0, **extra}
    np.save(f.with_suffix(".npy"), lg.astype(np.float32))
    json.dump(rec, open(f, "w"))
    print(f"[{tag}] seed {seed}: primary {rec['val1_primary']:.4f} ({rec['seconds']:.0f}s)", flush=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--what", choices=["lgbm", "lr"], required=True)
    pa.add_argument("--vars", required=True)
    args = pa.parse_args()
    arr, _ = ex.load()
    pn, y1 = naive_probs(arr["y_train"]), arr["y_val1"]
    if args.what == "lgbm":
        from gold_dl.models import lgbm as M
        best = [json.loads(l) for l in open(path("results", "m4") / "runs.jsonl")
                if '"model": "lgbm"' in l and '"stage": "final"' in l][0]["params"]
    else:
        from gold_dl.models import logreg as LR
    for var in args.vars.split(","):
        Xtr, Xv = tabs(arr, var)
        if args.what == "lgbm":
            for seed in (42, 43, 44):
                if (OUT / f"lgbm_{var}" / f"seed{seed}.json").exists():
                    continue
                t0 = time.time()
                models, info = M.fit_heads(Xtr, arr["y_train"], Xv, y1, best, seed, threads=6)
                save(f"lgbm_{var}", seed, M.predict_logits(models, Xv), y1, pn, t0,
                     {"n_inputs": int(Xtr.shape[1]), "trees": [i["best_iteration"] for i in info]})
        else:
            if (OUT / f"logregL1_{var}" / "seed0.json").exists():
                continue
            t0 = time.time()
            models, info = LR.fit_heads(Xtr, arr["y_train"], 0.01, "l1")
            save(f"logregL1_{var}", 0, LR.predict_logits(models, Xv), y1, pn, t0,
                 {"n_inputs": int(Xtr.shape[1]), "converged": all(i["converged"] for i in info), "heads": info})
    print(f"{args.what} {args.vars}: all done", flush=True)


if __name__ == "__main__":
    main()
