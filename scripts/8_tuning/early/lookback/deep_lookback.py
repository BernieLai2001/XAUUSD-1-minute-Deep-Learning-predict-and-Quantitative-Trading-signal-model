# 回看长度测试（深度模型，2026-12-03，用户要求"用过去哪些分钟，没测的全部都测"）
#   只用训练集和 val1，不碰 val2 和测试集 B；不改项目文件，结果存在本文件夹 runs/
#   训练方法和 4.8、正则化测试里的"单层 LSTM + L2 1e-3"完全相同（照抄 zoo/model_zoo.py 的 run，只去掉了画曲线用的训练集评估）：
#     Adam 1e-3，批量 256，L2 1e-3，不加 dropout；每 100 步在 val1 上算一次屏蔽空标签的交叉熵（不含 L2 惩罚项），最多 2,715 步；
#     最低点落在最后一步就把步数加倍重跑（最多 4 倍）；用 val1 损失最低那一步的 logits
#   序列模型（conv1d、lstm、bilstm、transformer）：回看 15 / 30 分钟；60 分钟用已有结果（正则化测试、4.8）
#   浅层神经网络（mlp）：从 60 分钟窗口里取 当前 1 分钟 / 最近 15 分钟（第 t、t−1、t−2、t−5、t−15 分钟，和 LightGBM 4.6 相同）/
#     全部 60 分钟；7 个时间点用 4.8 的结果。几种设置用的样本完全相同（样本在导出时按 60 分钟窗口挑过，更短的窗口是它的一部分）
#   用法：python deep_lookback.py --seed 42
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
sys.path.insert(0, str(_ROOT / "scripts/7_models"))
sys.path.insert(0, str(HERE.parent / "zoo"))
from gold_dl import experiment as ex
from gold_dl.evaluation import naive_probs

OUT = HERE / "runs"
EVAL_EVERY, BASE_STEPS, L2 = 100, 2715, 1e-3
MLP_LAGS = {"cur": [0], "m15": [0, 1, 2, 5, 15], "all60": list(range(60))}
JOBS = ["conv1d:15", "conv1d:30", "lstm:15", "lstm:30", "mlp:cur", "mlp:m15", "mlp:all60",
        "bilstm:15", "bilstm:30", "transformer:15", "transformer:30"]


def build(name, var, F):
    import keras
    from keras import layers as K
    if name in ("conv1d", "lstm"):                 # 和正则化测试完全相同的结构
        import regularization_test as R
        return R.build(name, F, int(var), {"l2": L2})
    if name == "mlp":                              # 和 4.8 的浅层神经网络相同，只是取的分钟不同
        r = keras.regularizers.L2(L2)
        inp = keras.Input((60, F))
        idx = [59 - k for k in MLP_LAGS[var]]
        x = K.Lambda(lambda z: keras.ops.take(z, idx, axis=1), name="lags")(inp)
        x = K.Flatten()(x)
        x = K.Dense(64, activation="relu", kernel_regularizer=r)(x)
        out = K.Reshape((6, 3))(K.Dense(18, dtype="float32", kernel_regularizer=r)(x))
        return keras.Model(inp, out, name=f"mlp_{var}"), keras.optimizers.Adam(1e-3)
    import model_zoo as Z                          # bilstm、transformer：和 4.8 完全相同，只改窗口长度
    return Z.build(name, int(var), F), keras.optimizers.Adam(1e-3)


def masked_ce(logits, y):
    z = logits - logits.max(-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    m = y >= 0
    return float(-np.take_along_axis(logp, np.maximum(y, 0)[..., None], -1)[..., 0][m].mean())


def run(arr, pn, name, var, seed, steps=BASE_STEPS):
    import keras
    from gold_dl.data_pipeline import make_dataset, masked_sparse_ce
    from gold_dl.models.deep import xy
    f = OUT / f"{name}_{var}" / f"seed{seed}.json"
    if f.exists():
        return json.load(open(f))
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    L = 60 if name == "mlp" else int(var)
    a = {k: arr[k] for k in ("X_all", "end_train", "y_train", "end_val1", "y_val1")}
    y1 = arr["y_val1"]
    ds_tr = xy(make_dataset(a, "train", lookback=L, seed=seed)).repeat()
    ds_v = xy(make_dataset(a, "val1", batch=1024, lookback=L)).cache()
    model, opt = build(name, var, arr["X_all"].shape[1])
    model.compile(optimizer=opt, loss=masked_sparse_ce)
    curve = {"step": [], "train_running": [], "val1": []}
    best = {"val1": np.inf, "step": 0, "logits": None}
    t0 = time.time()
    it = iter(ds_tr)
    for s0 in range(0, steps, EVAL_EVERY):
        n = min(EVAL_EVERY, steps - s0)
        losses = [float(model.train_on_batch(*next(it))) for _ in range(n)]
        lg = model.predict(ds_v, verbose=0)
        v = masked_ce(lg, y1)
        curve["step"].append(s0 + n)
        curve["train_running"].append(float(np.mean(losses)))
        curve["val1"].append(v)
        if v < best["val1"]:
            best = {"val1": v, "step": s0 + n, "logits": lg}
    if best["step"] == steps and steps < 4 * BASE_STEPS:
        print(f"  {name}:{var} seed {seed}: best at last step {steps}, rerun with {2 * steps} steps", flush=True)
        return run(arr, pn, name, var, seed, steps=2 * steps)
    rec = {"model": name, "var": var, "seed": seed, "lookback": L, "steps": steps, "params": int(model.count_params()),
           "best_step": best["step"], "best_val1_loss": best["val1"],
           "val1_primary": float(ex.primary(best["logits"], y1, pn)), "seconds": time.time() - t0, "curve": curve}
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f.with_suffix(".npy"), best["logits"].astype(np.float32))
    json.dump(rec, open(f, "w"))
    print(f"[{name}:{var}] seed {seed}: params {rec['params']}, best step {best['step']}/{steps}, "
          f"val1 loss {best['val1']:.4f}, primary {rec['val1_primary']:.4f} ({rec['seconds']:.0f}s)", flush=True)
    return rec


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--seed", type=int, required=True)
    pa.add_argument("--jobs", default=",".join(JOBS))
    args = pa.parse_args()
    arr, _ = ex.load()
    pn = naive_probs(arr["y_train"])
    for job in args.jobs.split(","):
        name, var = job.split(":")
        run(arr, pn, name, var, args.seed)
    print(f"seed {args.seed}: all done", flush=True)


if __name__ == "__main__":
    main()
