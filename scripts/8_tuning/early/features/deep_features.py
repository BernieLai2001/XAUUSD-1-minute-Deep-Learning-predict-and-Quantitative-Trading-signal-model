# 特征测试（深度模型，2026-12-04）：每次去掉一组特征（7 组）/ 加 7 个长历史特征
#   只用训练集和 val1，不碰 val2 和测试集 B；不改项目文件，结果存在本文件夹 runs/
#   训练方法和 lookback/deep_lookback.py 完全相同（= 正则化测试、4.8 的"单层 LSTM + L2 1e-3"）：
#     Adam 1e-3，批量 256，L2 1e-3，不加 dropout；每 100 步在 val1 上算一次屏蔽空标签的交叉熵，最多 2,715 步；
#     最低点落在最后一步就把步数加倍重跑（最多 4 倍）；用 val1 损失最低那一步的 logits
#   回看都是 60 分钟（现在的设置），只改输入的特征：
#     序列模型（conv1d、lstm、bilstm、transformer）：去掉一组 = 每一分钟都少这几列；加长历史 = 每一分钟都多 7 列
#     浅层神经网络（mlp）：和 LightGBM 一样取 7 个时间点；加长历史 = 只在当前这一分钟多 7 个数（和 LightGBM 相同）
#   full = 现在的设置，只用来核对本脚本能不能重现已有的结果（conv1d、mlp）
#   用法：python deep_features.py --seed 42 --jobs conv1d:full,conv1d:drop_time,...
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
sys.path.insert(0, str(HERE))
import common as C
from gold_dl import experiment as ex
from gold_dl.evaluation import naive_probs

OUT = HERE / "runs"
EVAL_EVERY, BASE_STEPS, L2, LB = 100, 2715, 1e-3, 60


def build(name, F, n_long):
    import keras
    from keras import layers as K
    if name in ("conv1d", "lstm"):                 # 和正则化测试完全相同的结构
        import regularization_test as R
        return R.build(name, F, LB, {"l2": L2})
    if name == "mlp" and n_long:                   # 7 个时间点 × 33 个特征，再加当前这一分钟的 7 个长历史特征（共 238 个数）
        r = keras.regularizers.L2(L2)
        F0, idx = F - n_long, [LB - 1 - k for k in C.LAGS7]
        inp = keras.Input((LB, F))
        a = K.Flatten()(K.Lambda(lambda z: keras.ops.take(z[:, :, :F0], idx, axis=1), name="lags7")(inp))
        b = K.Lambda(lambda z: z[:, -1, F0:], name="long_now")(inp)
        x = K.Dense(64, activation="relu", kernel_regularizer=r)(K.Concatenate()([a, b]))
        out = K.Reshape((6, 3))(K.Dense(18, dtype="float32", kernel_regularizer=r)(x))
        return keras.Model(inp, out, name="mlp_long7"), keras.optimizers.Adam(1e-3)
    import model_zoo as Z                          # mlp、bilstm、transformer：和 4.8 完全相同
    return Z.build(name, LB, F), keras.optimizers.Adam(1e-3)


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
    X, n_long = C.variant_X(arr, var)
    a = {"X_all": X, **{k: arr[k] for k in ("end_train", "y_train", "end_val1", "y_val1")}}
    y1 = arr["y_val1"]
    ds_tr = xy(make_dataset(a, "train", lookback=LB, seed=seed)).repeat()
    ds_v = xy(make_dataset(a, "val1", batch=1024, lookback=LB)).cache()
    model, opt = build(name, X.shape[1], n_long)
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
    rec = {"model": name, "var": var, "seed": seed, "n_features": int(X.shape[1]), "steps": steps,
           "params": int(model.count_params()), "best_step": best["step"], "best_val1_loss": best["val1"],
           "val1_primary": float(ex.primary(best["logits"], y1, pn)), "seconds": time.time() - t0, "curve": curve}
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f.with_suffix(".npy"), best["logits"].astype(np.float32))
    json.dump(rec, open(f, "w"))
    print(f"[{name}:{var}] seed {seed}: features {X.shape[1]}, params {rec['params']}, best step {best['step']}/{steps}, "
          f"val1 loss {best['val1']:.4f}, primary {rec['val1_primary']:.4f} ({rec['seconds']:.0f}s)", flush=True)
    return rec


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--seed", type=int, required=True)
    pa.add_argument("--jobs", required=True)
    args = pa.parse_args()
    arr, _ = ex.load()
    pn = naive_probs(arr["y_train"])
    for job in args.jobs.split(","):
        name, var = job.split(":")
        run(arr, pn, name, var, args.seed)
    print(f"seed {args.seed}: all done", flush=True)


if __name__ == "__main__":
    main()
