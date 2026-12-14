# CNN-BiLSTM 调参（第 1–8 步，每次只改一项，其余全用默认），在 cluster 的 H200 上跑
#   数据：4 年 MBP-1（2022-11-28 → 2026-09-29，UTC），70:15:15；33 个特征 + 23 个宏观特征 = 56 个
#   data/arrays_train_val1.npz 只有训练集和 val1（验证集按交易日的前一半）；val2、测试集不在包里
#   默认（M2 §5.2）：回看 60 分钟；Conv1D × 2（32 个卷积核、宽 5、same、BN + ReLU）→ BiLSTM 每个方向 64 → Dense 64（ReLU）
#     → dropout 0.2 → Dense 18 → 6 个头 × 3 类；Adam 1e-3；批量 256；L2 0.001（卷积、LSTM、全连接的权重）
#   早停：每 25,600 个训练样本（批量 256 = 100 步）在 val1 上算一次 loss；连续 10 个 epoch 没有新低就停，
#     用 val1 loss 最低的那一次；1 个 epoch = ceil(训练样本数 / 批量) 步；安全上限 100 个 epoch
#   每次记训练集（固定抽的 24,000 个样本）和 val1 的 loss、方向 AUC、主要指标，画 learning curve 用
#   用法：python cbl.py --seed 42 --jobs s0:default,s3:c64
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
os.environ.setdefault("GOLD_DL_ROOT", str(HERE))
import tensorflow as tf  # noqa: E402

for g in tf.config.list_physical_devices("GPU"):       # 几个进程共用一张 H200：显存按需分配
    tf.config.experimental.set_memory_growth(g, True)
import keras  # noqa: E402
from keras import layers as K  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from gold_dl import experiment as ex  # noqa: E402
from gold_dl.data_pipeline import make_dataset, masked_sparse_ce  # noqa: E402
from gold_dl.evaluation import naive_probs  # noqa: E402
from gold_dl.models.deep import xy  # noqa: E402

OUT = Path(os.environ.get("CBL_OUT", HERE / "runs"))
EVAL_SAMPLES, P_MAX, CAP_EPOCHS = 25_600, 10, int(os.environ.get("ES_CAP", 100))
CAP_STEPS = int(os.environ.get("CAP_STEPS", 0))            # 只在试跑时用：最多跑多少步

DEFAULT = dict(L=60, C=32, K=5, n_conv=2, U=64, D=64, dropout=0.2, l2=1e-3, noise=0.0, lr=1e-3, batch=256,
               features="all", recent=1.0)
# 每一步的设置：只写和默认不同的那一项
VAR = {
    "s0": {"default": {}},
    "s1": {"L15": {"L": 15}, "L30": {"L": 30}},                                       # 1 用过去哪些分钟
    "s2": {**{f"drop_{g}": {"features": f"drop_{g}"} for g in
              ["price_change", "trend", "momentum", "volatility", "order_flow", "liquidity", "time", "macro"]},
           "long7": {"features": "long7"}},                                           # 2 特征
    "s3": {"c16": {"C": 16}, "c64": {"C": 64}, "k3": {"K": 3}, "conv1": {"n_conv": 1},
           "u32": {"U": 32}, "u128": {"U": 128}, "d32": {"D": 32}},                   # 3 模型设置
    "s4": {"lr3e-4": {"lr": 3e-4}, "lr3e-3": {"lr": 3e-3}},                            # 4 学习率
    "s5": {"b128": {"batch": 128}, "b512": {"batch": 512}},                            # 5 批量
    "s6": {"l2_0": {"l2": 0.0}, "l2_0.01": {"l2": 0.01}, "do0": {"dropout": 0.0}, "do0.5": {"dropout": 0.5},
           "gn0.1": {"noise": 0.1}},                                                  # 6 防过拟合
    "s7": {"r25": {"recent": 0.25}, "r50": {"recent": 0.50}, "r75": {"recent": 0.75}},  # 7 训练数据量（最近的一部分）
    "s8": {"u256": {"U": 256}, "u512": {"U": 512}, "u1024": {"U": 1024},
           "c64u512d256": {"C": 64, "U": 512, "D": 256},
           "c128n3u768d256": {"C": 128, "n_conv": 3, "U": 768, "D": 256},
           "c128n3u1024d128": {"C": 128, "n_conv": 3, "U": 1024, "D": 128}},            # 8 加大参数（≤ 1,000 万）
}
GROUPS = {"price_change": ["d_open", "d_high", "d_low", "d_close"],
          "trend": ["ma_dist_15", "ma_dist_60", "ma_dist_240", "er_15", "er_60"],
          "momentum": ["ret_5", "ret_15", "ret_60", "rsi_14"],
          "volatility": ["atr_rel", "vol_ratio_5_60"],
          "order_flow": ["delta_ratio_1", "delta_ratio_5", "delta_ratio_15", "book_imb", "ofi_depth_adj"],
          "liquidity": ["spread_atr", "relvol_60"],
          "time": ["tod_sin", "tod_cos", "dow_mon", "dow_tue", "dow_wed", "dow_thu", "dow_fri",
                   "sess_london", "sess_ny", "sess_overlap", "sess_asia"]}


def config(step, var):
    return {**DEFAULT, **VAR[step][var]}


def features(arr, how):
    """返回这个设置用的 X_all：全部 56 个 / 去掉一组 / 加 7 个长历史特征"""
    X, names = arr["X_all"], list(arr["feature_names"])
    if how == "all":
        return X
    if how == "long7":
        return np.ascontiguousarray(np.hstack([X, arr["long7"]]))
    g = how[5:]
    drop = [n for n in names if n.startswith("m_")] if g == "macro" else GROUPS[g]
    assert drop and all(n in names for n in drop), g
    return np.ascontiguousarray(X[:, [i for i, n in enumerate(names) if n not in drop]])


def build(c, F):
    r = keras.regularizers.L2(c["l2"]) if c["l2"] > 0 else None
    x = [keras.Input((c["L"], F))] + ([K.GaussianNoise(c["noise"])] if c["noise"] > 0 else [])
    for _ in range(c["n_conv"]):
        x += [K.Conv1D(c["C"], c["K"], padding="same", kernel_regularizer=r), K.BatchNormalization(), K.ReLU()]
    x += [K.Bidirectional(K.LSTM(c["U"], kernel_regularizer=r, recurrent_regularizer=r)),
          K.Dense(c["D"], activation="relu", kernel_regularizer=r)]
    x += [K.Dropout(c["dropout"])] if c["dropout"] > 0 else []
    x += [K.Dense(18, dtype="float32", kernel_regularizer=r), K.Reshape((6, 3))]
    return keras.Sequential(x)


def sm(l):
    z = l - l.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def masked_ce(logits, y):
    z = logits - logits.max(-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    m = y >= 0
    return float(-np.take_along_axis(logp, np.maximum(y, 0)[..., None], -1)[..., 0][m].mean())


def dir_auc(p, y):
    """6 个头里碰到上下边界的样本，用"先碰上边界"的相对概率排序算 AUC，6 个头平均；预测太极端算不出时记 NaN"""
    with np.errstate(invalid="ignore", divide="ignore"):
        r = p[..., 0] / (p[..., 0] + p[..., 1])
    if not (np.isfinite(p).all() and np.isfinite(r).all()):
        return float("nan")
    out = []
    for j in range(6):
        hit = (y[:, j] == 0) | (y[:, j] == 1)
        out.append(roc_auc_score(y[hit, j] == 0, r[hit, j]))
    return float(np.mean(out))


def primary(lg, y, pn):
    return float(ex.primary(lg, y, pn)) if np.isfinite(lg).all() else float("nan")


def select(steps, val1_loss, P, spe):
    b = 0
    for i in range(len(steps)):
        if val1_loss[i] < val1_loss[b]:
            b = i
        if steps[i] - steps[b] >= P * spe:
            return steps[i], b
    return None, b


def run(arr, pn, step_name, var, seed):
    f = OUT / f"{step_name}_{var}" / f"seed{seed}.json"
    if f.exists():
        return
    c = config(step_name, var)
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    end_tr, y_tr = arr["end_train"], arr["y_train"]
    if c["recent"] < 1:                                 # 第 7 步：只用训练集里最近的一部分（训练集结束时间不变）
        k = len(end_tr) - int(round(c["recent"] * len(end_tr)))
        end_tr, y_tr = end_tr[k:], y_tr[k:]
    ev_idx = np.sort(rng.choice(len(end_tr), 24000, replace=False))
    X = features(arr, c["features"])
    a = {"X_all": X, "end_train": end_tr, "y_train": y_tr, "end_trev": end_tr[ev_idx], "y_trev": y_tr[ev_idx],
         "end_val1": arr["end_val1"], "y_val1": arr["y_val1"]}
    ys = {"train": a["y_trev"], "val1": a["y_val1"]}
    B, L = c["batch"], c["L"]
    spe = math.ceil(len(end_tr) / B)
    every = EVAL_SAMPLES // B
    ds_tr = xy(make_dataset(a, "train", batch=B, lookback=L, seed=seed)).repeat()
    ds_ev = {"train": xy(make_dataset(a, "trev", batch=1024, lookback=L)).cache(),
             "val1": xy(make_dataset(a, "val1", batch=1024, lookback=L)).cache()}
    model = build(c, X.shape[1])
    model.compile(optimizer=keras.optimizers.Adam(c["lr"]), loss=masked_sparse_ce)
    curve = {"step": [], "train_running": [], **{f"{k}_{m}": [] for k in ys for m in ("loss", "dir_auc", "primary")}}
    keep, best_loss, best_step, step = {}, np.inf, 0, 0
    t0 = time.time()
    it = iter(ds_tr)
    while True:
        losses = [float(model.train_on_batch(*next(it))) for _ in range(every)]
        step += every
        curve["step"].append(step)
        curve["train_running"].append(float(np.mean(losses)))
        for k, d in ds_ev.items():
            lg = model.predict(d, verbose=0)
            v = masked_ce(lg, ys[k]) if np.isfinite(lg).all() else float("nan")
            curve[f"{k}_loss"].append(v)
            curve[f"{k}_dir_auc"].append(dir_auc(sm(lg), ys[k]))
            curve[f"{k}_primary"].append(primary(lg, ys[k], pn))
            if k == "val1" and v < best_loss:
                best_loss, best_step = v, step
                keep[step] = lg.astype(np.float32)
        if step - best_step >= P_MAX * spe:
            reason = f"连续 {P_MAX} 个 epoch 没有创新低"
            break
        if step >= CAP_EPOCHS * spe or (CAP_STEPS and step >= CAP_STEPS):
            reason = f"到了安全上限（{step} 步）"
            break
    sel = {}
    for P in range(1, P_MAX + 1):
        stop, b = select(curve["step"], [x if np.isfinite(x) else np.inf for x in curve["val1_loss"]], P, spe)
        sel[str(P)] = {"stop_step": stop, "best_step": curve["step"][b], "val1_primary": curve["val1_primary"][b]}
    need = sorted({v["best_step"] for v in sel.values()} & set(keep))
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f.with_suffix(".npz"), **{f"step{s}": keep[s] for s in need})
    rec = {"step": step_name, "var": var, "seed": seed, "config": c, "n_features": int(X.shape[1]),
           "n_train": int(len(end_tr)), "steps_per_epoch": spe, "eval_every": every, "p_max": P_MAX,
           "cap_epochs": CAP_EPOCHS, "stop_reason": reason, "ran_steps": step,
           "params": int(sum(int(np.prod(w.shape)) for w in model.trainable_weights)), "seconds": time.time() - t0,
           "device": [d.name for d in tf.config.list_physical_devices("GPU")], "select": sel, "curve": curve}
    json.dump(rec, open(f, "w"))
    s = sel[str(P_MAX)]
    print(f"[{step_name}:{var}] seed {seed}: {rec['params']:,} 个参数，跑了 {step / spe:.1f} 个 epoch（{reason}），"
          f"选中 {s['best_step'] / spe:.1f}，主要指标 {s['val1_primary']:.4f}（{rec['seconds'] / 60:.1f} 分钟）", flush=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--seed", type=int, required=True)
    pa.add_argument("--jobs", required=True)
    args = pa.parse_args()
    arr = dict(np.load(HERE / "data" / "arrays_train_val1.npz", allow_pickle=False))
    pn = naive_probs(arr["y_train"])                    # 朴素基准用全部训练集（第 7 步也一样，分数才能比）
    for job in args.jobs.split(","):
        s, var = job.split(":")
        run(arr, pn, s, var, args.seed)
    print(f"seed {args.seed}: all done", flush=True)


if __name__ == "__main__":
    main()
