# 第 6 步（防过拟合）LightGBM：由 step3/lgbm_arch.py 改来，只换 arch6.LGBM 里的参数
# 第 3 步（模型本身的设置）：照抄 learning_curve/lgbm_lc.py；输入 = 默认（7 个时间点、全部 33 个特征），只改 arch.LGBM 里的一个参数；基准 = 第 1 步的 lgbm_l7
# 以下是原文件说明：LightGBM 的 learning curve（随树的数量变化），第 1 步的 3 种取法 × 种子 42 / 43 / 44（2026-12-04 用户同意：按"连续 500 棵"跑）
#   训练方法照抄 gold_dl/models/lgbm.py 的 fit_heads（M4 最终参数、6 个头各一个、每个头只用自己有标签的样本、6 个线程），只改早停：
#     原来：连续 50 棵没有改进就停，最多 2,000 棵；这里：连续 500 棵没有改进才停，安全上限 10,000 棵（正常碰不到）
#     前面每一棵树都和什么时候停无关（同样的种子和数据），所以"50 棵"的结果能从同一次训练里按 LightGBM 的规则重放出来，
#     应和原来那次（lookback/runs/lgbm_*）一模一样（下面核对）
#   每 10 棵（10 轮，每轮 3 棵，一类一棵）记一次：训练集里固定抽的 24,000 个样本（抽法和深度模型相同）和 val1 上的
#     loss（6 个头合起来的交叉熵，和深度模型同一个算法）、方向 AUC、主要指标；横轴到 6 个头里最早停下的那个为止（这之前每个头都有树）
#   最终模型：每个头用自己 val1 loss 最低的那一轮（"50 棵"和"500 棵"两种规则都存 val1 的预测）
#   只用训练集和 val1，不碰 val2 和测试集 B；不改项目文件。用法：python lgbm_lc.py --vars cur,m15,l7 --seeds 42,43,44
from pathlib import Path as _Path  # 仓库里的相对位置（调参时这里写的是本机临时文件夹的绝对路径）
_TUNE = _Path(__file__).resolve().parents[1]   # scripts/8_tuning
_ROOT = _TUNE.parents[1]   # 项目根目录
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "learning_curve")); sys.path.insert(0, str(_ROOT / "src")); sys.path.insert(0, str(_TUNE / "early" / "features"))
import lc_runs as LC  # noqa: E402  （masked_ce、dir_auc、sm 和深度模型的 learning curve 完全相同）
import lightgbm as lgb  # noqa: E402
import tab_features as TF  # noqa: E402
import arch6 as A  # noqa: E402
from gold_dl import experiment as ex  # noqa: E402
from gold_dl.config import path  # noqa: E402
from gold_dl.evaluation import naive_probs  # noqa: E402
from gold_dl.models.tabular import make_tabular  # noqa: E402

OUT = Path(__file__).resolve().parent / "runs_lgbm"
PATIENCE, CAP = int(os.environ.get("LGB_PATIENCE", 500)), int(os.environ.get("LGB_CAP", 10000))
EVERY, THREADS = 10, 6
LAGS = {"cur": [0], "m15": [0, 1, 2, 5, 15], "l7": [0, 1, 2, 5, 15, 30, 59]}
OLD = Path(str(_TUNE / "early" / "lookback/runs"))


def replay(hist, rounds):
    """LightGBM 的早停规则：严格变小才算改进；离上一次改进满 rounds 轮就停。返回（最好的是第几轮（从 1 数）、停在第几轮）"""
    b = 0
    for i in range(len(hist)):
        if hist[i] < hist[b]:
            b = i
        elif i - b >= rounds:
            return b + 1, i + 1
    return b + 1, None


def logsm(raw):
    z = raw - raw.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def run(arr, pn, params, var, seed):
    f = OUT / f"lgbm_{var}" / f"seed{seed}.json"
    if f.exists():
        return
    t0 = time.time()
    Xtr, Xv = TF.tabs(arr, "full")
    params = {**params, **A.LGBM[var]}   # 第 6 步：只改这一个参数
    Y, Yv = arr["y_train"], arr["y_val1"]
    ev_idx = np.sort(np.random.default_rng(seed).choice(len(arr["end_train"]), 24000, replace=False))
    Xe, Ye = Xtr[ev_idx], Y[ev_idx]
    heads, raw_v, raw_e, fin = [], [], [], {"50": [], "500": []}
    for j in range(Y.shape[1]):
        m, mv = Y[:, j] >= 0, Yv[:, j] >= 0
        p = {"objective": "multiclass", "num_class": 3, "verbose": -1, "seed": seed, "num_threads": THREADS,
             "bagging_freq": 1 if params["bagging_fraction"] < 1 else 0, **params}
        ds = lgb.Dataset(Xtr[m], Y[m, j], free_raw_data=False)
        dv = lgb.Dataset(Xv[mv], Yv[mv, j], reference=ds)
        hist = {}
        b = lgb.train(p, ds, CAP, valid_sets=[dv],
                      callbacks=[lgb.early_stopping(PATIENCE, verbose=False), lgb.record_evaluation(hist)],
                      keep_training_booster=True)   # 保留停之前训练的全部轮数（不加这个，lgb.train 会把模型截到最好那一轮，曲线就画不到之后）
        h = hist["valid_0"]["multi_logloss"]
        b50, s50 = replay(h, 50)
        b500, s500 = replay(h, PATIENCE)
        assert b500 == b.best_iteration, (b500, b.best_iteration)
        n = b.current_iteration()
        assert n == (s500 or CAP), (n, s500)          # 训练的轮数 = 500 轮规则停下的那一轮
        heads.append({"trained": n, "best_50": b50, "stop_50": s50, "best_500": b500, "stop_500": s500,
                      "hit_cap": s500 is None, "val1_logloss_50": h[b50 - 1], "val1_logloss_500": h[b500 - 1]})
        # 每 10 轮累加一次原始分数（各轮的分数可以直接相加），得到"用前 k 轮"时的预测
        rv, re_, cv, ce = [], [], np.zeros((len(Xv), 3)), np.zeros((len(Xe), 3))
        for k0 in range(0, n - n % EVERY, EVERY):
            cv = cv + b.predict(Xv, start_iteration=k0, num_iteration=EVERY, raw_score=True)
            ce = ce + b.predict(Xe, start_iteration=k0, num_iteration=EVERY, raw_score=True)
            rv.append(cv.astype(np.float32))
            re_.append(ce.astype(np.float32))
        chk = b.predict(Xv, num_iteration=len(rv) * EVERY, raw_score=True)
        assert np.allclose(chk, rv[-1], atol=1e-4), np.abs(chk - rv[-1]).max()
        raw_v.append(rv)
        raw_e.append(re_)
        for key, bi in (("50", b50), ("500", b500)):
            fin[key].append(logsm(b.predict(Xv, num_iteration=bi, raw_score=True)))
        print(f"  [lgbm_{var}] seed {seed} 头 {j}: 训练了 {n} 轮；50 棵规则选第 {b50} 轮；500 棵规则选第 {b500} 轮"
              f"{'（到了安全上限）' if s500 is None else ''}", flush=True)
    kmax = min(len(r) for r in raw_v)                      # 每个头都还有树的范围
    curve = {"trees": [], **{f"{k}_{mm}": [] for k in ("train", "val1") for mm in ("loss", "dir_auc", "primary")}}
    for i in range(kmax):
        curve["trees"].append((i + 1) * EVERY)
        for key, raws, yy in (("train", raw_e, Ye), ("val1", raw_v, Yv)):
            lg = logsm(np.stack([raws[j][i] for j in range(6)], axis=1).astype(np.float64))
            curve[f"{key}_loss"].append(LC.masked_ce(lg, yy))
            curve[f"{key}_dir_auc"].append(LC.dir_auc(LC.sm(lg), yy))
            curve[f"{key}_primary"].append(float(ex.primary(lg, yy, pn)))
    lg50, lg500 = np.stack(fin["50"], axis=1), np.stack(fin["500"], axis=1)
    rec = {"model": "lgbm", "var": var, "seed": seed, "patience": PATIENCE, "cap": CAP, "every": EVERY, "heads": heads,
           "val1_primary_50": float(ex.primary(lg50, Yv, pn)), "val1_primary_500": float(ex.primary(lg500, Yv, pn)),
           "n_inputs": int(Xtr.shape[1]),
           "seconds": time.time() - t0, "curve": curve}
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f.with_suffix(".npz"), rule50=lg50.astype(np.float32), rule500=lg500.astype(np.float32))
    json.dump(rec, open(f, "w"))
    print(f"[lgbm_{var}] seed {seed}: 输入 {rec['n_inputs']} 列，主要指标 50 棵 {rec['val1_primary_50']:.4f} → 500 棵 {rec['val1_primary_500']:.4f}；"
          f"每个头停在 {[h['stop_500'] for h in heads]} 轮（{rec['seconds']:.0f}s）", flush=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--vars", required=True)
    pa.add_argument("--seeds", default="42,43,44")
    args = pa.parse_args()
    arr, _ = ex.load()
    pn = naive_probs(arr["y_train"])
    params = [json.loads(l) for l in open(path("results", "m4") / "runs.jsonl")
              if '"model": "lgbm"' in l and '"stage": "final"' in l][0]["params"]
    for var in args.vars.split(","):
        for s in args.seeds.split(","):
            run(arr, pn, params, var, int(s))
    print("lgbm: all done", flush=True)


if __name__ == "__main__":
    main()
