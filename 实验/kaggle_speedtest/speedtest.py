# Kaggle 测速（2026-12-04）：和本地早停重跑（es_runs.py）完全相同的训练方法，只跑一小段，计时
#   1. Conv1D 60 分钟、种子 42：跑 2 个 epoch（1,810 步），每 100 步在训练集固定抽的 24,000 个样本和 val1 上算 loss、方向 AUC
#      训练时间和"每 100 步算一次"的时间分开记；曲线和本地 Mac 那次比，看差多少（GPU 和 CPU 不会一模一样）
#   2. 单层 LSTM 60 分钟、种子 42：同样跑 1 个 epoch（905 步）
#   数据只有训练集和 val1（data_train_val1.npz；不含 val2 和测试集 B）
#   在 Kaggle Notebook（加速器选 GPU）里：把这个文件夹作为私有数据集加进来，然后运行
#     !cp -r /kaggle/input/<数据集名>/* /kaggle/working/ && cd /kaggle/working && python speedtest.py
#   结果打印出来，同时存成 /kaggle/working/speed_result.json
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
os.environ.setdefault("GOLD_DL_ROOT", str(HERE))
sys.path.insert(0, str(HERE))
import keras  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from gold_dl import experiment as ex  # noqa: E402
from gold_dl.data_pipeline import make_dataset, masked_sparse_ce  # noqa: E402
from gold_dl.evaluation import naive_probs  # noqa: E402
from gold_dl.models.deep import xy  # noqa: E402

EVAL_EVERY, L, L2 = 100, 60, 1e-3
STEPS = {"conv1d": int(sys.argv[1]) if len(sys.argv) > 1 else 1810, "lstm": int(sys.argv[2]) if len(sys.argv) > 2 else 905}


def build(name, F):
    """和 regularization_test.py 的 build(name, F, 60, {"l2": 1e-3}) 完全相同"""
    r = keras.regularizers.L2(L2)
    layers = [keras.Input((L, F))]
    if name == "lstm":
        layers.append(keras.layers.LSTM(64, kernel_regularizer=r, recurrent_regularizer=r))
    else:
        layers += [keras.layers.Conv1D(64, 5, activation="relu", kernel_regularizer=r),
                   keras.layers.Conv1D(64, 5, activation="relu", kernel_regularizer=r),
                   keras.layers.GlobalAveragePooling1D()]
    layers += [keras.layers.Dense(18, dtype="float32", kernel_regularizer=r), keras.layers.Reshape((6, 3))]
    return keras.Sequential(layers), keras.optimizers.Adam(1e-3)


def masked_ce(logits, y):
    z = logits - logits.max(-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    m = y >= 0
    return float(-np.take_along_axis(logp, np.maximum(y, 0)[..., None], -1)[..., 0][m].mean())


def dir_auc(lg, y):
    z = np.exp(lg - lg.max(-1, keepdims=True))
    p = z / z.sum(-1, keepdims=True)
    out = []
    for j in range(6):
        hit = (y[:, j] == 0) | (y[:, j] == 1)
        out.append(roc_auc_score(y[hit, j] == 0, p[hit, j, 0] / (p[hit, j, 0] + p[hit, j, 1])))
    return float(np.mean(out))


def run(arr, pn, name, seed, steps):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    ev_idx = np.sort(np.random.default_rng(seed).choice(len(arr["end_train"]), 24000, replace=False))
    a = {"X_all": arr["X_all"], "end_train": arr["end_train"], "y_train": arr["y_train"],
         "end_trev": arr["end_train"][ev_idx], "y_trev": arr["y_train"][ev_idx],
         "end_val1": arr["end_val1"], "y_val1": arr["y_val1"]}
    ys = {"train": a["y_trev"], "val1": a["y_val1"]}
    ds_tr = xy(make_dataset(a, "train", lookback=L, seed=seed)).repeat()
    ds_ev = {k: xy(make_dataset(a, "trev" if k == "train" else "val1", batch=1024, lookback=L)).cache() for k in ys}
    model, opt = build(name, arr["X_all"].shape[1])
    model.compile(optimizer=opt, loss=masked_sparse_ce)
    curve = {"step": [], "train_loss": [], "val1_loss": [], "val1_dir_auc": [], "val1_primary": []}
    t_train = t_eval = 0.0
    it = iter(ds_tr)
    t_all = time.time()
    for s0 in range(0, steps, EVAL_EVERY):
        t0 = time.time()
        for _ in range(min(EVAL_EVERY, steps - s0)):
            model.train_on_batch(*next(it))
        t1 = time.time()
        curve["step"].append(s0 + EVAL_EVERY)
        for k, d in ds_ev.items():
            lg = model.predict(d, verbose=0)
            curve[f"{k}_loss"].append(masked_ce(lg, ys[k]))
            if k == "val1":
                curve["val1_dir_auc"].append(dir_auc(lg, ys[k]))
                curve["val1_primary"].append(float(ex.primary(lg, ys[k], pn)))
        t2 = time.time()
        t_train, t_eval = t_train + t1 - t0, t_eval + t2 - t1
        if len(curve["step"]) == 1:
            print(f"  [{name}] 第 1 段（含编译）训练 {t1 - t0:.1f}s、评估 {t2 - t1:.1f}s", flush=True)
    total = time.time() - t_all
    ep = steps / 905
    res = {"model": name, "seed": seed, "steps": steps, "epochs": ep, "total_s": total, "train_s": t_train, "eval_s": t_eval,
           "per_epoch_s": total / ep, "train_per_epoch_s": t_train / ep, "eval_per_epoch_s": t_eval / ep, "curve": curve}
    print(f"[{name}] {ep:.1f} 个 epoch 共 {total:.0f}s：每个 epoch {total / ep:.1f}s（训练 {t_train / ep:.1f}s + 每 100 步评估 {t_eval / ep:.1f}s）",
          flush=True)
    return res


def main():
    print("TensorFlow", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU") or "没有（在用 CPU）", flush=True)
    d = np.load(HERE / "data_train_val1.npz")
    arr = {k: d[k] for k in d.files}
    pn = naive_probs(arr["y_train"])
    out = {"device": str(tf.config.list_physical_devices("GPU")), "tf": tf.__version__, "runs": []}
    for name in ("conv1d", "lstm"):
        if STEPS[name] > 0:
            out["runs"].append(run(arr, pn, name, 42, STEPS[name]))
    ref = json.load(open(HERE / "ref_mac_conv1d_60_seed42.json"))
    c = out["runs"][0]["curve"]
    n = min(len(c["step"]), len(ref["step"]))
    assert c["step"][:n] == ref["step"][:n]
    diff = float(np.abs(np.array(c["val1_loss"][:n]) - np.array(ref["val1_loss"][:n])).max())
    out["vs_mac"] = {"points": n, "val1_loss_max_abs_diff": diff,
                     "mac_per_epoch_s_with_6_parallel": ref["seconds"] / (ref["ran_steps"] / 905)}
    print(f"和本地 Mac 那次比：前 {n} 个记录点 val1 loss 最大差 {diff:.1e}；Mac（6 个同时跑）每个 epoch "
          f"{out['vs_mac']['mac_per_epoch_s_with_6_parallel']:.1f}s", flush=True)
    dst = Path("/kaggle/working") if Path("/kaggle/working").exists() else HERE
    json.dump(out, open(dst / "speed_result.json", "w"), ensure_ascii=False)
    print("存到", dst / "speed_result.json")


if __name__ == "__main__":
    main()
