# M6 测试集评估：最终模型（CNN-BiLSTM，50 个特征，种子 42/43/44，已在 m6-frozen 标签冻结）
#   预测用 app 同一套代码（live/cbl_numpy.py，NumPy 前向计算），不用 TensorFlow
#   数据：数据构建/gold_build_long/model_data/model_arrays.npz（4 年，UTC，70:15:15）
#     val = 验证集，按交易日分成前后两半：val1 选设置、早停、拟合温度；val2 和测试集只用来报告
#     测试集只在这里用一次
#   指标（和 M4、M5 相同）：
#     主要指标 = 6 个头 log-loss 相对各自朴素基准（训练集三类比例）的改进，再等权平均；原始概率和校准后（温度在 val1 上按头拟合）各报一次
#     方向 AUC = 碰到止盈或止损的样本，用 p(止盈)/(p(止盈)+p(止损)) 排序，6 个头平均；
#       95% 区间：按交易日有放回重抽样 200 次（随机种子 0），3 个种子的 AUC 先平均再取 2.5% 和 97.5% 分位（和 M5 report_cbl.py 相同）
#     macro F1、各类 F1、Brier（6 个头平均）
#   先核对：用这里的数据和代码在 val1 上算出的 logits，必须和训练时在 H200 上存下的 val1 logits 一致
#   用法：python 实验/M6_test_eval/eval_final_cbl.py --ref <放 seed*.val1_logits.npy 的文件夹>
#   输出：实验/M6_test_eval/out/final_cbl.json（指标）、final_cbl_logits.npz（val 和测试集的 logits，不进 Git）
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
M5 = ROOT / "实验" / "M5_cnn_bilstm_h200"
sys.path.insert(0, str(M5 / "src"))
sys.path.insert(0, str(ROOT / "live"))
os.environ.setdefault("GOLD_DL_ROOT", str(M5))
from cbl_numpy import CBL  # noqa: E402
from gold_dl.evaluation import (calibrate, fit_temperature, model_metrics, naive_probs,  # noqa: E402
                                softmax, val_halves)
from gold_dl.timeutil import trade_date  # noqa: E402

SEEDS, L, B_BOOT, BATCH = (42, 43, 44), 60, 200, 4096
ARR = ROOT / "数据构建" / "gold_build_long" / "model_data" / "model_arrays.npz"
MODEL = ROOT / "live" / "model"
OUT = HERE / "out"
HEADS = ["long_H15", "long_H30", "long_H60", "short_H15", "short_H30", "short_H60"]


def predict(model, X, ends):
    """按批取 60 分钟窗口 X[e-59 : e+1] 算 logits"""
    off = np.arange(-L + 1, 1)
    out = np.empty((len(ends), 6, 3), np.float64)
    for i in range(0, len(ends), BATCH):
        e = ends[i:i + BATCH]
        out[i:i + BATCH] = model.logits(X[e[:, None] + off[None, :]])
    return out


def boot_weights(time_ns, ends):
    """按交易日有放回重抽样 B_BOOT 次，每一行是一组样本权重"""
    days = np.asarray(trade_date(pd.DatetimeIndex(pd.to_datetime(time_ns[ends]))))
    ud, dix = np.unique(days, return_inverse=True)
    rng = np.random.default_rng(0)
    W = np.stack([np.bincount(rng.integers(0, len(ud), len(ud)), minlength=len(ud))[dix] for _ in range(B_BOOT)])
    return W.astype(np.float64), len(ud), (str(pd.Timestamp(ud[0]).date()), str(pd.Timestamp(ud[-1]).date()))


def dir_auc_w(p, y, Wm):
    """方向 AUC（同分算一半），Wm 每一行是一组样本权重；返回每一行的 AUC（6 个头平均）"""
    out = []
    for j in range(6):
        hit = (y[:, j] == 0) | (y[:, j] == 1)
        sc = p[hit, j, 0] / (p[hit, j, 0] + p[hit, j, 1])
        o = np.argsort(sc, kind="mergesort")
        s, pos, w = sc[o], (y[hit, j] == 0)[o], Wm[:, hit][:, o]
        start = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        wp, wn = np.add.reduceat(w * pos, start, axis=1), np.add.reduceat(w * ~pos, start, axis=1)
        out.append((wp * (np.cumsum(wn, axis=1) - 0.5 * wn)).sum(1) / (wp.sum(1) * wn.sum(1)))
    return np.mean(out, axis=0)


def metrics(p, y, pn):
    _, s = model_metrics(p, y, pn, HEADS)
    return {k: float(s[k]) for k in ["improvement", "macro_f1", "f1_tp", "f1_sl", "f1_timeout", "brier", "logloss"]
            if k in s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="训练时存下的 seed*.val1_logits.npy 所在文件夹")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    a = np.load(ARR, allow_pickle=False)
    names = list(a["feature_names"])
    pn = naive_probs(a["y_train"])
    end_val, y_val, end_te, y_te = a["end_val"], a["y_val"], a["end_test"], a["y_test"]
    h1, h2, _ = val_halves(pd.to_datetime(a["time_ns"][end_val]))
    print(f"val1 {h1.sum():,}，val2 {h2.sum():,}，测试集 {len(end_te):,} 个样本", flush=True)

    sets = {"val2": (end_val[h2], y_val[h2]), "test": (end_te, y_te)}
    W = {k: boot_weights(a["time_ns"], e) for k, (e, _) in sets.items()}
    for k, (_, n, span) in W.items():
        print(f"{k}：{n} 个交易日（{span[0]} → {span[1]}）", flush=True)

    logits, per_seed, check, sec = {}, {}, {}, {}
    for s in SEEDS:
        m = CBL(MODEL / f"seed{s}.weights.npz", MODEL / f"seed{s}.keras")
        feats = json.load(open(MODEL / f"seed{s}.json"))["features"]
        X = np.ascontiguousarray(a["X_all"][:, [names.index(f) for f in feats]])
        t0 = time.time()
        lv = predict(m, X, end_val)
        lt = predict(m, X, end_te)
        sec[s] = time.time() - t0
        ref = np.load(Path(args.ref) / f"seed{s}.val1_logits.npy")
        d = float(np.abs(lv[h1] - ref).max())
        assert lv[h1].shape == ref.shape and d < 5e-3, (s, lv[h1].shape, ref.shape, d)
        check[s] = d
        T = fit_temperature(lv[h1], y_val[h1])                     # 温度只在 val1 上拟合
        logits[s] = {"val": lv, "test": lt}
        per_seed[s] = {"T": T.tolist(), **{
            f"{k}_{kind}": metrics(softmax(l) if kind == "raw" else calibrate(l, T), y, pn)
            for k, (l, y) in {"val2": (lv[h2], y_val[h2]), "test": (lt, y_te)}.items() for kind in ("raw", "cal")}}
        print(f"seed {s}：val1 核对最大差 {d:.2e}；{len(end_val) + len(end_te):,} 个窗口 {sec[s]:.0f} 秒；"
              f"主要指标 val2 {per_seed[s]['val2_raw']['improvement']:.4f}，测试集 {per_seed[s]['test_raw']['improvement']:.4f}",
              flush=True)

    res = {"model": "CNN-BiLSTM, 50 features, frozen at tag m6-frozen", "seeds": list(SEEDS),
           "n": {"val1": int(h1.sum()), "val2": int(h2.sum()), "test": int(len(end_te))},
           "trading_days": {k: {"n": W[k][1], "first": W[k][2][0], "last": W[k][2][1]} for k in W},
           "val1_check_max_diff": check, "per_seed": per_seed,
           "seconds_per_window": float(np.mean([sec[s] / (len(end_val) + len(end_te)) for s in SEEDS]))}

    # 跨种子：均值 ± 标准差
    summ = {}
    for key in per_seed[SEEDS[0]]:
        if key == "T":
            continue
        for mk in per_seed[SEEDS[0]][key]:
            v = [per_seed[s][key][mk] for s in SEEDS]
            summ[f"{key}.{mk}"] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
    res["mean_sd"] = summ

    # 方向 AUC：每个种子的点估计，加交易日重抽样的 95% 区间
    for k, (_, y) in sets.items():
        key = "val" if k == "val2" else "test"
        ps = [softmax(logits[s][key][h2] if k == "val2" else logits[s][key]) for s in SEEDS]
        one = np.ones((1, len(y)))
        est = [float(dir_auc_w(p, y, one)[0]) for p in ps]
        b = np.mean([dir_auc_w(p, y, W[k][0]) for p in ps], axis=0)
        lo, hi = np.percentile(b, [2.5, 97.5])
        res[f"dir_auc_{k}"] = {"per_seed": est, "mean": float(np.mean(est)), "sd": float(np.std(est, ddof=1)),
                               "ci95": [float(lo), float(hi)], "rule1_pass": bool(lo > 0.5)}
        # app 用的是 3 个种子平均后的概率：单独再报一次
        pe = np.mean(ps, axis=0)
        res[f"ensemble_{k}"] = {**metrics(pe, y, pn), "dir_auc": float(dir_auc_w(pe, y, one)[0])}
        print(f"{k}：方向 AUC {np.mean(est):.4f} ± {np.std(est, ddof=1):.4f}，95% 区间 [{lo:.4f}, {hi:.4f}]；"
              f"3 个种子平均的概率：主要指标 {res[f'ensemble_{k}']['improvement']:.4f}", flush=True)

    json.dump(res, open(OUT / "final_cbl.json", "w"), indent=1, ensure_ascii=False)
    np.savez_compressed(OUT / "final_cbl_logits.npz",
                        **{f"seed{s}_{k}": logits[s][k].astype(np.float32) for s in SEEDS for k in ("val", "test")},
                        end_val=end_val, end_test=end_te, val_half1=h1)
    for k in ["val2_raw.improvement", "test_raw.improvement", "val2_cal.improvement", "test_cal.improvement",
              "test_raw.macro_f1"]:
        print(f"{k:24s} {summ[k]['mean']:.4f} ± {summ[k]['sd']:.4f}")
    print("写好：", OUT / "final_cbl.json")


if __name__ == "__main__":
    main()
