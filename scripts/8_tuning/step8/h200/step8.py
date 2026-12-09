# M5 第 8 步（提高参数量），在 cluster 的 H200 上跑
#   训练方法和本机第 1–7 步完全相同（learning_curve/es_runs.py 的早停）：
#     每 100 步在 val1 上算一次 loss；连续 10 个 epoch（10 × 905 步）没有新低就停，用 val1 loss 最低的那一步；安全上限 100 个 epoch
#     每 100 步记训练集（固定抽的 24,000 个样本）和 val1 的 loss、方向 AUC、主要指标（画 learning curve 用）
#   结构和第 3 步的 arch.py 相同，只把宽度/层数换掉；L2 = 0.001、批量 256、Adam 1e-3，不加 dropout 和噪声
#   数据：data/arrays_train_val1.npz 只有训练集和 val1（val2、测试集 A/B 不在包里）
#   GPU 和 Mac 的计算结果不会逐位相同，所以默认设置（conv1d:f64、lstm:u64、mlp:h64）也在 H200 上重跑，作为这一步的基准
#   用法：python step8.py --seed 42 --jobs conv1d:f256,lstm:u512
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

OUT = Path(os.environ.get("STEP8_OUT", HERE / "runs"))
EVAL_EVERY, SPE = 100, 905
P_MAX, CAP_EPOCHS = 10, int(os.environ.get("ES_CAP", 100))
CAP_STEPS = int(os.environ.get("CAP_STEPS", 0))            # 只在试跑时用：最多跑多少步
L, L2 = 60, 1e-3
LAGS7 = [0, 1, 2, 5, 15, 30, 59]
DEFAULT = {"conv1d": {"filters": 64, "kernel": 5, "layers": 2}, "lstm": {"units": 64}, "mlp": {"units": 64, "layers": 1}}
VAR = {"conv1d": {"f64": {}, "f256": {"filters": 256}, "f512": {"filters": 512}, "f128n3": {"filters": 128, "layers": 3},
                  "f1024": {"filters": 1024}, "f2048": {"filters": 2048}},
       "lstm": {"u64": {}, "u256": {"units": 256}, "u512": {"units": 512}, "u1024": {"units": 1024}, "u2048": {"units": 2048}},
       "mlp": {"h64": {}, "h1024": {"units": 1024}, "h4096": {"units": 4096}, "h16384": {"units": 16384}}}


def build(name, var, F):
    c = {**DEFAULT[name], **VAR[name][var]}
    r = keras.regularizers.L2(L2)
    if name == "mlp":                                   # 和第 3 步 arch.py 相同：7 个时间点拉平 → Dense
        inp = keras.Input((L, F))
        idx = [L - 1 - k for k in LAGS7]
        x = K.Flatten()(K.Lambda(lambda z: keras.ops.take(z, idx, axis=1), name="lags7")(inp))
        for _ in range(c["layers"]):
            x = K.Dense(c["units"], activation="relu", kernel_regularizer=r)(x)
        out = K.Reshape((6, 3))(K.Dense(18, dtype="float32", kernel_regularizer=r)(x))
        return keras.Model(inp, out, name="mlp"), keras.optimizers.Adam(1e-3)
    layers = [keras.Input((L, F))]
    if name == "lstm":
        layers.append(K.LSTM(c["units"], kernel_regularizer=r, recurrent_regularizer=r))
    else:
        layers += [K.Conv1D(c["filters"], c["kernel"], activation="relu", kernel_regularizer=r) for _ in range(c["layers"])]
        layers.append(K.GlobalAveragePooling1D())
    layers += [K.Dense(18, dtype="float32", kernel_regularizer=r), K.Reshape((6, 3))]
    return keras.Sequential(layers), keras.optimizers.Adam(1e-3)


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


def select(steps, val1_loss, P):
    b = 0
    for i in range(len(steps)):
        if val1_loss[i] < val1_loss[b]:
            b = i
        if steps[i] - steps[b] >= P * SPE:
            return steps[i], b
    return None, b


def run(arr, pn, name, var, seed):
    f = OUT / f"{name}_{var}" / f"seed{seed}.json"
    if f.exists():
        return
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    ev_idx = np.sort(rng.choice(len(arr["end_train"]), 24000, replace=False))
    a = {"X_all": arr["X_all"], "end_train": arr["end_train"], "y_train": arr["y_train"],
         "end_trev": arr["end_train"][ev_idx], "y_trev": arr["y_train"][ev_idx],
         "end_val1": arr["end_val1"], "y_val1": arr["y_val1"]}
    ys = {"train": a["y_trev"], "val1": a["y_val1"]}
    ds_tr = xy(make_dataset(a, "train", batch=256, lookback=L, seed=seed)).repeat()
    ds_ev = {"train": xy(make_dataset(a, "trev", batch=1024, lookback=L)).cache(),
             "val1": xy(make_dataset(a, "val1", batch=1024, lookback=L)).cache()}
    model, opt = build(name, var, arr["X_all"].shape[1])
    model.compile(optimizer=opt, loss=masked_sparse_ce)
    curve = {"step": [], "train_running": [], **{f"{k}_{m}": [] for k in ys for m in ("loss", "dir_auc", "primary")}}
    keep, best_loss, best_step, step = {}, np.inf, 0, 0
    t0 = time.time()
    it = iter(ds_tr)
    while True:
        losses = [float(model.train_on_batch(*next(it))) for _ in range(EVAL_EVERY)]
        step += EVAL_EVERY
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
        if step - best_step >= P_MAX * SPE:
            reason = f"连续 {P_MAX} 个 epoch 没有创新低"
            break
        if step >= CAP_EPOCHS * SPE or (CAP_STEPS and step >= CAP_STEPS):
            reason = f"到了安全上限（{step} 步）"
            break
    sel = {}
    for P in range(1, P_MAX + 1):
        stop, b = select(curve["step"], [x if np.isfinite(x) else np.inf for x in curve["val1_loss"]], P)
        sel[str(P)] = {"stop_step": stop, "best_step": curve["step"][b], "val1_primary": curve["val1_primary"][b]}
    need = sorted({v["best_step"] for v in sel.values()} & set(keep))
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f.with_suffix(".npz"), **{f"step{s}": keep[s] for s in need})
    rec = {"model": name, "var": var, "seed": seed, "lookback": L, "steps_per_epoch": SPE, "eval_every": EVAL_EVERY,
           "p_max": P_MAX, "cap_epochs": CAP_EPOCHS, "stop_reason": reason, "ran_steps": step,
           "params": int(model.count_params()), "seconds": time.time() - t0,
           "device": [d.name for d in tf.config.list_physical_devices("GPU")], "select": sel, "curve": curve}
    json.dump(rec, open(f, "w"))
    s = sel[str(P_MAX)]
    print(f"[{name}:{var}] seed {seed}: {rec['params']:,} 个参数，跑了 {step / SPE:.1f} 个 epoch（{reason}），"
          f"选中 {s['best_step'] / SPE:.1f}，主要指标 {s['val1_primary']:.4f}（{rec['seconds'] / 60:.1f} 分钟）", flush=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--seed", type=int, required=True)
    pa.add_argument("--jobs", required=True)
    args = pa.parse_args()
    arr = dict(np.load(HERE / "data" / "arrays_train_val1.npz", allow_pickle=False))
    pn = naive_probs(arr["y_train"])
    for job in args.jobs.split(","):
        name, var = job.split(":")
        run(arr, pn, name, var, args.seed)
    print(f"seed {args.seed}: all done", flush=True)


if __name__ == "__main__":
    main()
