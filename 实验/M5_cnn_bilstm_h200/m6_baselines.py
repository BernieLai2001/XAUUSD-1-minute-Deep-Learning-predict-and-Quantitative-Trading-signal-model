# M6 测试集评估的基准模型：在 4 年数据上用 M5 最后选定的设置重新训练，存下模型，再对整个验证集和测试集各预测一次
#   数据：data/arrays_m6_full.npz（tools/make_package_m6.py 做的；训练集、验证集、测试集，56 个特征 + 7 个长历史特征）
#   和 M5 相同：选设置、早停只看 val1（验证集按交易日的前一半）；val2 和测试集只用来报告
#   模型（设置来自 M5 调参；M5 报告表 1）：
#     logreg：多项逻辑回归，L1，C = 0.01；输入 = 7 个时间点（t、t−1、t−2、t−5、t−15、t−30、t−59）× 56 个特征；没有随机性，只跑一次
#     lgbm  ：LightGBM "best"（lgbm_best.py：7 个时间点 × 56 + 7 个长历史特征，每片叶子至少 8,000，其余 = M4 设置）；
#             按 val1 log-loss 早停（连续 500 轮没有新低），每个头用自己最好的那一轮
#     conv1d：Conv1D × 2（64 个卷积核、宽 5、ReLU、不补边）→ 全局平均池化 → Dense 18；L2 0.001（M5 第 6 步选定）
#     lstm  ：单层 LSTM 64 → Dense 18；L2 0.001（M5 第 6 步选定）
#     深度模型：回看 60 分钟，Adam 1e-3，批量 256；每 100 步在 val1 上算一次 loss，连续 10 个 epoch 没有新低就停，
#             恢复 val1 loss 最低那一次的权重（和 cbl.py 相同）
#   输出：runs_m6/<模型>/seed<s>.npz（val_logits = 整个验证集，test_logits = 测试集）+ .json（设置、val1 主要指标、用时）；
#         深度模型另存 seed<s>.weights.h5，LightGBM 存 seed<s>_head<j>.txt
#   用法：python m6_baselines.py --models lgbm --seeds 42,43,44 --threads 16
#         python m6_baselines.py --models conv1d,lstm --seeds 42
#         python m6_baselines.py --models logreg
#         python m6_baselines.py --smoke   （试跑：20 万个训练样本、很少的轮数，只检查能不能跑通）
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
from gold_dl import experiment as ex  # noqa: E402
from gold_dl.evaluation import naive_probs  # noqa: E402
from gold_dl.models.tabular import make_tabular  # noqa: E402

LAGS7 = [0, 1, 2, 5, 15, 30, 59]
OUT = Path(os.environ.get("M6_OUT", HERE / "runs_m6"))
LGBM = {"learning_rate": 0.03, "num_leaves": 63, "max_depth": 6, "min_data_in_leaf": 8000,
        "feature_fraction": 0.7, "bagging_fraction": 0.5, "lambda_l2": 10}
L, BATCH, LR, L2, P_MAX, EVAL_SAMPLES, CAP_EPOCHS = 60, 256, 1e-3, 1e-3, 10, 25_600, 100


def logsm(raw):
    z = raw - raw.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def masked_ce(logits, y):
    logp = logsm(logits)
    m = y >= 0
    return float(-np.take_along_axis(logp, np.maximum(y, 0)[..., None], -1)[..., 0][m].mean())


def save(name, seed, val_lg, test_lg, rec, arr, pn):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    h1 = arr["val_half1"]
    rec = {"model": name, "seed": seed, **rec,
           "val1_primary": float(ex.primary(val_lg[h1].astype(np.float64), arr["y_val"][h1], pn))}
    np.savez_compressed(d / f"seed{seed}.npz", val_logits=val_lg.astype(np.float32), test_logits=test_lg.astype(np.float32))
    json.dump(rec, open(d / f"seed{seed}.json", "w"), indent=1, default=float)
    print(f"[{name}] seed {seed}: val1 主要指标 {rec['val1_primary']:.4f}（{rec['seconds'] / 60:.1f} 分钟）", flush=True)


def tab(arr, rows, long7):
    X = make_tabular(arr["X_all"], rows, LAGS7)
    return np.ascontiguousarray(np.hstack([X, arr["long7"][rows]]) if long7 else X)


# ---------------- 逻辑回归 ----------------
def run_logreg(arr, pn, smoke):
    from gold_dl.models import logreg as LRM
    t0 = time.time()
    tr = arr["end_train"][:200_000] if smoke else arr["end_train"]
    ytr = arr["y_train"][:len(tr)]
    models, info = LRM.fit_heads(tab(arr, tr, False), ytr, 0.01, "l1")
    vl = LRM.predict_logits(models, tab(arr, arr["end_val"], False))
    tl = LRM.predict_logits(models, tab(arr, arr["end_test"], False))
    save("logreg", 0, vl, tl, {"C": 0.01, "penalty": "l1", "n_inputs": 7 * 56, "heads": info,
                               "seconds": time.time() - t0}, arr, pn)


# ---------------- LightGBM ----------------
def run_lgbm(arr, pn, seed, threads, smoke):
    import lightgbm as lgb
    t0 = time.time()
    tr = arr["end_train"][:200_000] if smoke else arr["end_train"]
    Y, h1 = arr["y_train"][:len(tr)], arr["val_half1"]
    Xtr, Xval, Xte = tab(arr, tr, True), tab(arr, arr["end_val"], True), tab(arr, arr["end_test"], True)
    Yv1 = arr["y_val"][h1]
    patience, cap = (10, 50) if smoke else (500, 10_000)
    d = OUT / "lgbm"
    d.mkdir(parents=True, exist_ok=True)
    vl, tl, heads = [], [], []
    for j in range(6):
        m, mv = Y[:, j] >= 0, Yv1[:, j] >= 0
        p = {"objective": "multiclass", "num_class": 3, "verbose": -1, "seed": seed, "num_threads": threads,
             "bagging_freq": 1, **LGBM}
        ds = lgb.Dataset(Xtr[m], Y[m, j])
        dv = lgb.Dataset(Xval[h1][mv], Yv1[mv, j], reference=ds)
        b = lgb.train(p, ds, cap, valid_sets=[dv], callbacks=[lgb.early_stopping(patience, verbose=False)])
        best = b.best_iteration
        b.save_model(str(d / f"seed{seed}_head{j}.txt"), num_iteration=best)
        vl.append(logsm(b.predict(Xval, num_iteration=best, raw_score=True)))
        tl.append(logsm(b.predict(Xte, num_iteration=best, raw_score=True)))
        heads.append({"best": best, "trained": b.current_iteration()})
        print(f"  [lgbm] seed {seed} 头 {j}: 选第 {best} 轮", flush=True)
    save("lgbm", seed, np.stack(vl, 1), np.stack(tl, 1),
         {"params": LGBM, "long7": True, "n_inputs": int(Xtr.shape[1]), "patience": patience, "heads": heads,
          "seconds": time.time() - t0}, arr, pn)


# ---------------- Conv1D、单层 LSTM ----------------
def build(name, F):
    import keras
    from keras import layers as K
    r = keras.regularizers.L2(L2)
    x = [keras.Input((L, F))]
    if name == "lstm":
        x += [K.LSTM(64, kernel_regularizer=r, recurrent_regularizer=r)]
    else:
        x += [K.Conv1D(64, 5, activation="relu", kernel_regularizer=r) for _ in range(2)] + [K.GlobalAveragePooling1D()]
    x += [K.Dense(18, dtype="float32", kernel_regularizer=r), K.Reshape((6, 3))]
    return keras.Sequential(x)


def run_deep(arr, pn, name, seed, smoke):
    import keras
    import tensorflow as tf
    from gold_dl.data_pipeline import make_dataset, masked_sparse_ce
    from gold_dl.models.deep import xy
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    t0 = time.time()
    h1 = arr["val_half1"]
    tr = arr["end_train"][:200_000] if smoke else arr["end_train"]
    a = {"X_all": arr["X_all"], "end_train": tr, "y_train": arr["y_train"][:len(tr)],
         "end_val1": arr["end_val"][h1], "y_val1": arr["y_val"][h1],
         "end_val": arr["end_val"], "y_val": arr["y_val"], "end_test": arr["end_test"], "y_test": arr["y_test"]}
    spe = math.ceil(len(tr) / BATCH)
    every = EVAL_SAMPLES // BATCH
    cap = (3 * every) if smoke else CAP_EPOCHS * spe
    it = iter(xy(make_dataset(a, "train", batch=BATCH, lookback=L, seed=seed)).repeat())
    dv1 = xy(make_dataset(a, "val1", batch=1024, lookback=L)).cache()
    model = build(name, arr["X_all"].shape[1])
    model.compile(optimizer=keras.optimizers.Adam(LR), loss=masked_sparse_ce)
    best_loss, best_step, best_w, step, curve = np.inf, 0, None, 0, []
    while True:
        for _ in range(every):
            model.train_on_batch(*next(it))
        step += every
        lg = model.predict(dv1, verbose=0)
        v = masked_ce(lg.astype(np.float64), a["y_val1"]) if np.isfinite(lg).all() else float("nan")
        curve.append([step, v])
        if v < best_loss:
            best_loss, best_step, best_w = v, step, [w.copy() for w in model.get_weights()]
        if step - best_step >= P_MAX * spe or step >= cap:
            break
    model.set_weights(best_w)
    tf.config.experimental.enable_tensor_float_32_execution(False)   # 预测时不用 TF32，结果和批量大小无关
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(d / f"seed{seed}.weights.h5"))
    vl = model.predict(xy(make_dataset(a, "val", batch=1024, lookback=L)), verbose=0)
    tl = model.predict(xy(make_dataset(a, "test", batch=1024, lookback=L)), verbose=0)
    save(name, seed, vl, tl, {"params": int(sum(int(np.prod(w.shape)) for w in model.trainable_weights)),
                              "l2": L2, "lr": LR, "batch": BATCH, "lookback": L, "steps_per_epoch": spe,
                              "best_epoch": best_step / spe, "ran_epoch": step / spe, "val1_loss_curve": curve,
                              "tf": tf.__version__, "keras": keras.__version__,
                              "device": [g.name for g in tf.config.list_physical_devices("GPU")],
                              "seconds": time.time() - t0}, arr, pn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="logreg,lgbm,conv1d,lstm")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    global OUT
    if args.smoke:
        OUT = HERE / "smoke_m6"
    arr = dict(np.load(HERE / "data" / "arrays_m6_full.npz", allow_pickle=False))
    assert str(arr["time_zone"]) == "UTC" and arr["X_all"].shape[1] == 56 and arr["long7"].shape[1] == 7
    pn = naive_probs(arr["y_train"])
    print(f"训练 {len(arr['end_train']):,}、验证 {len(arr['end_val']):,}（val1 {int(arr['val_half1'].sum()):,}）、"
          f"测试 {len(arr['end_test']):,} 个样本", flush=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    for m in args.models.split(","):
        if m == "logreg":
            if not (OUT / "logreg" / "seed0.json").exists():
                run_logreg(arr, pn, args.smoke)
            continue
        for s in seeds:
            if (OUT / m / f"seed{s}.json").exists():
                print(f"[{m}] seed {s}: 已经跑完，跳过", flush=True)
                continue
            if m == "lgbm":
                run_lgbm(arr, pn, s, args.threads, args.smoke)
            else:
                run_deep(arr, pn, m, s, args.smoke)
    print("全部结束", flush=True)


if __name__ == "__main__":
    main()
