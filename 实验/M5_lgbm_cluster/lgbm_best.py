# LightGBM：用第 1–7 步调参得到的最佳设置，在 4 年数据上跑（和 CNN-BiLSTM 同一份数据、同一个 val1），在 cluster 的 CPU 上跑
#   数据：data/arrays_train_val1.npz（4 年 MBP-1，UTC，70:15:15；56 个特征 = 33 个 + 23 个宏观）；只有训练集和 val1
#   输入：7 个时间点（第 t、t−1、t−2、t−5、t−15、t−30、t−59 分钟）× 56 个特征 = 392 列（第 1 步：7 个时间点最好）
#   两个设置，各跑种子 42 / 43 / 44：
#     default：M4 最终参数（学习率 0.03、63 片叶子、最深 6 层、每片叶子至少 2,000、特征比例 0.7、样本比例 0.5、L2 = 10）
#     best   ：default + 第 2 步"更好"的"加 7 个长历史特征"（多 7 列，只加在当前这一分钟）
#                      + 第 3 步"更好"的"每片叶子至少 8,000"；第 1、6、7 步没有"更好"的，保持 default
#   训练：6 个头各一个三分类模型，每个头只用自己有标签的样本；按 val1 log-loss 早停，连续 500 轮没有新低才停，安全上限 10,000 轮
#     （和调参时 lgbm_lc.py 完全相同），每个头用自己 val1 loss 最低的那一轮
#   每 10 轮记一次训练集（固定抽的 24,000 个样本）和 val1 的 loss、方向 AUC、主要指标（画 learning curve 用）
#   用法：python lgbm_best.py --vars default,best --seeds 42,43,44 --threads 16
#         python lgbm_best.py --smoke   （试跑：20 万个样本、50 轮，只检查能不能跑通）
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
os.environ.setdefault("GOLD_DL_ROOT", str(HERE))
import lightgbm as lgb  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from gold_dl import experiment as ex  # noqa: E402
from gold_dl.evaluation import naive_probs  # noqa: E402
from gold_dl.models.tabular import make_tabular  # noqa: E402

LAGS7 = [0, 1, 2, 5, 15, 30, 59]
M4 = {"learning_rate": 0.03, "num_leaves": 63, "max_depth": 6, "min_data_in_leaf": 2000,
      "feature_fraction": 0.7, "bagging_fraction": 0.5, "lambda_l2": 10}
VARS = {"default": {"long7": False, "params": {}},
        "best": {"long7": True, "params": {"min_data_in_leaf": 8000}}}
EVERY = 10
OUT = HERE / "runs_lgbm"


def logsm(raw):
    z = raw - raw.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def masked_ce(logp, y):
    m = y >= 0
    return float(-np.take_along_axis(logp, np.maximum(y, 0)[..., None], -1)[..., 0][m].mean())


def dir_auc(logp, y):
    p = np.exp(logp)
    r = p[..., 0] / (p[..., 0] + p[..., 1])
    out = []
    for j in range(6):
        hit = (y[:, j] == 0) | (y[:, j] == 1)
        out.append(roc_auc_score(y[hit, j] == 0, r[hit, j]))
    return float(np.mean(out))


def replay(hist, rounds):
    """LightGBM 的早停规则：严格变小才算改进；离上一次改进满 rounds 轮就停。返回（最好的是第几轮（从 1 数）、停在第几轮）"""
    b = 0
    for i in range(len(hist)):
        if hist[i] < hist[b]:
            b = i
        elif i - b >= rounds:
            return b + 1, i + 1
    return b + 1, None


def tabs(arr, long7, tr_rows):
    Xtr = make_tabular(arr["X_all"], tr_rows, LAGS7)
    Xv = make_tabular(arr["X_all"], arr["end_val1"], LAGS7)
    if long7:
        Xtr = np.hstack([Xtr, arr["long7"][tr_rows]])
        Xv = np.hstack([Xv, arr["long7"][arr["end_val1"]]])
    return np.ascontiguousarray(Xtr), np.ascontiguousarray(Xv)


def run(arr, pn, var, seed, threads, patience, cap, out, n_sub=None):
    f = out / f"lgbm_{var}" / f"seed{seed}.json"
    if f.exists():
        print(f"[lgbm_{var}] seed {seed}: 已经跑完，跳过", flush=True)
        return
    t0 = time.time()
    tr_rows, Y = arr["end_train"], arr["y_train"]
    if n_sub:                                       # 只有试跑用
        tr_rows, Y = tr_rows[:n_sub], Y[:n_sub]
    Xtr, Xv = tabs(arr, VARS[var]["long7"], tr_rows)
    Yv = arr["y_val1"]
    params = {**M4, **VARS[var]["params"]}
    ev_idx = np.sort(np.random.default_rng(seed).choice(len(tr_rows), min(24000, len(tr_rows)), replace=False))
    Xe, Ye = Xtr[ev_idx], Y[ev_idx]
    heads, raw_v, raw_e, fin = [], [], [], []
    for j in range(6):
        m, mv = Y[:, j] >= 0, Yv[:, j] >= 0
        p = {"objective": "multiclass", "num_class": 3, "verbose": -1, "seed": seed, "num_threads": threads,
             "bagging_freq": 1 if params["bagging_fraction"] < 1 else 0, **params}
        ds = lgb.Dataset(Xtr[m], Y[m, j], free_raw_data=False)
        dv = lgb.Dataset(Xv[mv], Yv[mv, j], reference=ds)
        hist = {}
        th = time.time()
        b = lgb.train(p, ds, cap, valid_sets=[dv],
                      callbacks=[lgb.early_stopping(patience, verbose=False), lgb.record_evaluation(hist)],
                      keep_training_booster=True)   # 保留停之前的全部轮数，曲线才能画到最好那一轮之后
        h = hist["valid_0"]["multi_logloss"]
        best, stop = replay(h, patience)
        assert best == b.best_iteration, (best, b.best_iteration)
        n = b.current_iteration()
        assert best <= n, (best, n)
        heads.append({"trained": n, "best": best, "stop": stop, "hit_cap": stop is None,
                      "val1_logloss": h[best - 1], "seconds": time.time() - th})
        rv, re_, cv, ce = [], [], np.zeros((len(Xv), 3)), np.zeros((len(Xe), 3))
        for k0 in range(0, n - n % EVERY, EVERY):    # 每 10 轮累加一次原始分数，得到"用前 k 轮"时的预测
            cv = cv + b.predict(Xv, start_iteration=k0, num_iteration=EVERY, raw_score=True)
            ce = ce + b.predict(Xe, start_iteration=k0, num_iteration=EVERY, raw_score=True)
            rv.append(cv.astype(np.float32))
            re_.append(ce.astype(np.float32))
        raw_v.append(rv)
        raw_e.append(re_)
        fin.append(logsm(b.predict(Xv, num_iteration=best, raw_score=True)))
        print(f"  [lgbm_{var}] seed {seed} 头 {j}: 训练了 {n} 轮，选第 {best} 轮{'（到了安全上限）' if stop is None else ''}"
              f"（{heads[-1]['seconds'] / 60:.1f} 分钟）", flush=True)
    kmax = min(len(r) for r in raw_v)
    curve = {"trees": [], **{f"{k}_{mm}": [] for k in ("train", "val1") for mm in ("loss", "dir_auc", "primary")}}
    for i in range(kmax):
        curve["trees"].append((i + 1) * EVERY)
        for key, raws, yy in (("train", raw_e, Ye), ("val1", raw_v, Yv)):
            lg = logsm(np.stack([raws[j][i] for j in range(6)], axis=1).astype(np.float64))
            curve[f"{key}_loss"].append(masked_ce(lg, yy))
            curve[f"{key}_dir_auc"].append(dir_auc(lg, yy))
            curve[f"{key}_primary"].append(float(ex.primary(lg, yy, pn)))
    lgv = np.stack(fin, axis=1)
    rec = {"model": "lgbm", "var": var, "seed": seed, "params": params, "long7": VARS[var]["long7"],
           "n_inputs": int(Xtr.shape[1]), "n_train": int(len(tr_rows)), "patience": patience, "cap": cap, "every": EVERY,
           "threads": threads, "heads": heads, "val1_primary": float(ex.primary(lgv, Yv, pn)),
           "val1_dir_auc": dir_auc(lgv, Yv), "seconds": time.time() - t0, "curve": curve}
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f.with_suffix(".npz"), val1_logp=lgv.astype(np.float32))
    json.dump(rec, open(f, "w"))
    print(f"[lgbm_{var}] seed {seed}: 输入 {rec['n_inputs']} 列，主要指标 {rec['val1_primary']:.4f}，方向 AUC {rec['val1_dir_auc']:.4f}，"
          f"每个头选 {[x['best'] for x in heads]} 轮（{rec['seconds'] / 60:.1f} 分钟）", flush=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--vars", default="default,best")
    pa.add_argument("--seeds", default="42,43,44")
    pa.add_argument("--threads", type=int, default=16)
    pa.add_argument("--smoke", action="store_true")
    args = pa.parse_args()
    arr = dict(np.load(HERE / "data" / "arrays_train_val1.npz", allow_pickle=False))
    assert str(arr["time_zone"]) == "UTC" and arr["X_all"].shape[1] == 56 and arr["long7"].shape[1] == 7
    pn = naive_probs(arr["y_train"])                    # 朴素基准用全部训练集（和 CNN-BiLSTM 相同）
    print(f"LightGBM {lgb.__version__}；训练 {len(arr['end_train']):,} 个、val1 {len(arr['end_val1']):,} 个样本", flush=True)
    if args.smoke:
        for var in ("default", "best"):
            run(arr, pn, var, 42, args.threads, 10, 50, HERE / "smoke_lgbm", n_sub=200000)
        print("试跑通过", flush=True)
        return
    for var in args.vars.split(","):
        for s in args.seeds.split(","):
            run(arr, pn, var, int(s), args.threads, 500, 10000, OUT)
    print("全部结束", flush=True)


if __name__ == "__main__":
    main()
