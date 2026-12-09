# 基础深度模型对比（2026-12-03，清单和判断规则已经过用户同意）
#   5 个模型：浅层神经网络（输入 = LightGBM 用的 231 个数）、GRU、双向 LSTM、TCN、小型 Transformer
#   训练方法和正则化测试里的"单层 LSTM + L2 1e-3"完全相同（照抄 scripts/7_models/regularization_test.py 的 run）：
#     Adam 1e-3，批量 256，L2 1e-3（加在所有权重矩阵上，不加在偏置上），不加 dropout；
#     每 100 步在 val1 上算一次屏蔽空标签的交叉熵（不含 L2 惩罚项），最多 2,715 步；
#     最低点落在最后一步就把步数加倍重跑（最多 4 倍）；用 val1 损失最低那一步的权重
#   每个模型 3 个种子（42 / 43 / 44）。只用训练集和 val1，不碰 val2 和测试集 B；不改项目文件，结果存在本文件夹 runs/
#   用法：python model_zoo.py --seeds 42        （先每个模型跑 1 个种子，看时间）
#         python model_zoo.py --seeds 43,44
#         python model_zoo.py --check             （只搭模型、打印参数个数，不训练）
from pathlib import Path as _Path  # 仓库里的相对位置（调参时这里写的是本机临时文件夹的绝对路径）
_TUNE = _Path(__file__).resolve().parents[2]   # scripts/8_tuning
_ROOT = _TUNE.parents[1]   # 项目根目录
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(_ROOT / "src"))
from gold_dl import experiment as ex
from gold_dl.config import CFG
from gold_dl.evaluation import naive_probs

OUT = Path(__file__).resolve().parent / "runs"
MODELS = ["mlp", "gru", "bilstm", "tcn", "transformer"]
EVAL_EVERY, BASE_STEPS, L2 = 100, 2715, 1e-3
LAGS = [0, 1, 2, 5, 15, 30, 59]          # 和 LightGBM 的 lags7 相同（gold_dl/models/tabular.py）


def build(name, L, F):
    import keras
    from keras import layers as K
    r = keras.regularizers.L2(L2)
    inp = keras.Input((L, F))
    if name == "mlp":                     # 浅层神经网络：从 60 分钟窗口里取出和 LightGBM 相同的 7 分钟 × 33 个特征
        idx = [L - 1 - k for k in LAGS]
        x = K.Lambda(lambda z: keras.ops.take(z, idx, axis=1), name="lags7")(inp)
        x = K.Flatten()(x)                # 231 个数
        x = K.Dense(64, activation="relu", kernel_regularizer=r)(x)
    elif name == "gru":
        x = K.GRU(64, kernel_regularizer=r, recurrent_regularizer=r)(inp)
    elif name == "bilstm":                # 窗口里全是过去的数据，反方向读一遍也不会看到未来
        x = K.Bidirectional(K.LSTM(64, kernel_regularizer=r, recurrent_regularizer=r))(inp)
    elif name == "tcn":                   # 5 层膨胀因果卷积 + 残差，感受野 1 + 2 × (1+2+4+8+16) = 63 分钟 ≥ 60
        x = inp
        for i, d in enumerate([1, 2, 4, 8, 16]):
            y = K.Conv1D(64, 3, padding="causal", dilation_rate=d, activation="relu", kernel_regularizer=r)(x)
            x = y if i == 0 else K.Add()([x, y])
        x = K.Lambda(lambda z: z[:, -1, :], name="last_step")(x)
    elif name == "transformer":           # 2 层编码器，4 个注意力头，d = 64，固定的正弦位置编码，不加 dropout
        d = 64
        pos, i2 = np.arange(L)[:, None], np.arange(0, d, 2)[None, :]
        pe = np.zeros((L, d), np.float32)
        pe[:, 0::2], pe[:, 1::2] = np.sin(pos / 10000 ** (i2 / d)), np.cos(pos / 10000 ** (i2 / d))
        x = K.Dense(d, kernel_regularizer=r)(inp)
        x = K.Lambda(lambda z: z + pe[None], name="pos_enc")(x)
        for _ in range(2):
            a = K.MultiHeadAttention(num_heads=4, key_dim=d // 4, kernel_regularizer=r)(x, x)
            x = K.LayerNormalization()(K.Add()([x, a]))
            f = K.Dense(2 * d, activation="relu", kernel_regularizer=r)(x)
            f = K.Dense(d, kernel_regularizer=r)(f)
            x = K.LayerNormalization()(K.Add()([x, f]))
        x = K.GlobalAveragePooling1D()(x)
    else:
        raise ValueError(name)
    out = K.Reshape((6, 3))(K.Dense(18, dtype="float32", kernel_regularizer=r)(x))
    return keras.Model(inp, out, name=name)


def masked_ce(logits, y):
    """和 regularization_test.masked_ce 相同（不含 L2 惩罚项）"""
    z = logits - logits.max(-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    m = y >= 0
    return float(-np.take_along_axis(logp, np.maximum(y, 0)[..., None], -1)[..., 0][m].mean())


def run(arr, p_naive, name, seed, steps=BASE_STEPS):
    import keras
    from gold_dl.data_pipeline import make_dataset, masked_sparse_ce
    from gold_dl.models.deep import xy
    f = OUT / name / f"seed{seed}.json"
    if f.exists():
        return json.load(open(f))
    keras.utils.set_random_seed(seed)
    L = CFG["pipeline"]["lookback"]
    rng = np.random.default_rng(seed)
    ev_idx = np.sort(rng.choice(len(arr["end_train"]), 24000, replace=False))
    a = {"X_all": arr["X_all"], "end_train": arr["end_train"], "y_train": arr["y_train"],
         "end_trev": arr["end_train"][ev_idx], "y_trev": arr["y_train"][ev_idx],
         "end_val1": arr["end_val1"], "y_val1": arr["y_val1"]}
    ys = {"train_eval": a["y_trev"], "val1": a["y_val1"]}
    ds_tr = xy(make_dataset(a, "train", seed=seed)).repeat()
    ds_ev = {k: xy(make_dataset(a, s, batch=1024)).cache() for k, s in (("train_eval", "trev"), ("val1", "val1"))}
    model = build(name, L, arr["X_all"].shape[1])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=masked_sparse_ce)
    curve = {"step": [], "train_running": [], "train_eval": [], "val1": []}
    best = {"val1": np.inf, "step": 0, "logits": None}
    t0 = time.time()
    it = iter(ds_tr)
    for s0 in range(0, steps, EVAL_EVERY):
        n = min(EVAL_EVERY, steps - s0)
        losses = [float(model.train_on_batch(*next(it))) for _ in range(n)]
        lg = {k: model.predict(d, verbose=0) for k, d in ds_ev.items()}
        curve["step"].append(s0 + n)
        curve["train_running"].append(float(np.mean(losses)))
        for k in ys:
            curve[k].append(masked_ce(lg[k], ys[k]))
        if curve["val1"][-1] < best["val1"]:
            best = {"val1": curve["val1"][-1], "step": s0 + n, "logits": lg["val1"]}
    if best["step"] == steps and steps < 4 * BASE_STEPS:
        print(f"  {name} seed {seed}: best at last step {steps}, rerun with {2 * steps} steps", flush=True)
        return run(arr, p_naive, name, seed, steps=2 * steps)
    rec = {"model": name, "seed": seed, "steps": steps, "params": int(model.count_params()),
           "best_step": best["step"], "best_val1_loss": best["val1"],
           "val1_primary": float(ex.primary(best["logits"], arr["y_val1"], p_naive)),
           "seconds": time.time() - t0, "curve": curve}
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f.with_suffix(".npy"), best["logits"].astype(np.float32))
    json.dump(rec, open(f, "w"))
    print(f"[{name}] seed {seed}: params {rec['params']}, best step {best['step']}/{steps}, val1 loss {best['val1']:.4f}, "
          f"primary {rec['val1_primary']:.4f} ({rec['seconds']:.0f}s)", flush=True)
    return rec


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--seeds", default="42")
    pa.add_argument("--models", default=",".join(MODELS))
    pa.add_argument("--check", action="store_true")
    args = pa.parse_args()
    if args.check:
        import keras
        x = np.random.default_rng(0).normal(size=(4, 60, 33)).astype(np.float32)
        for m in args.models.split(","):
            mdl = build(m, 60, 33)
            print(f"{m:12s} params {mdl.count_params():7d}  output {tuple(mdl(x).shape)}")
        return
    arr, _ = ex.load()
    p_naive = naive_probs(arr["y_train"])
    for s in [int(v) for v in args.seeds.split(",")]:
        for m in args.models.split(","):
            run(arr, p_naive, m, s)


if __name__ == "__main__":
    main()
