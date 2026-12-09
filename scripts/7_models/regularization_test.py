# M4 正则化测试：在"按步早停"的基准上，每次只加一种正则化，单层 LSTM 和 Conv1D 各测一遍
#   python scripts/7_models/regularization_test.py            （约 2 小时，Apple Metal；已跑完的设置会跳过）
# 基准：结构与 M4 相同（gold_dl.models.deep），Adam 1e-3，批量 256，不加 dropout；
#   每 100 步在 val1 上算一次屏蔽空标签的交叉熵（不含 L2 惩罚项），最多 2,715 步（3 个 epoch），用 val1 损失最低那一步的权重
#   如果最低点就在最后一步，自动把步数加倍重跑（最多 4 倍），保证看到了最低点
# 第 1 步，每种方法单独测（每个设置 3 个种子 42 / 43 / 44）：
#   dropout   输出层前的 Dropout                       0.1 / 0.2 / 0.3 / 0.5
#   sdrop     输入端整条丢掉特征（SpatialDropout1D；
#             和 LSTM 自带的输入 dropout 是同一个操作）  0.1 / 0.2 / 0.3
#   adamw     AdamW 权重衰减                           0.01 / 0.1 / 1
#   l2        L2（加在所有权重上，和 AdamW 对比）       1e-5 / 1e-4 / 1e-3
#   noise     输入加高斯噪声（特征已标准化）             标准差 0.05 / 0.1 / 0.2
#   ema       权重的指数移动平均（评估用平均后的权重）    0.99 / 0.999
# 判断规则（事先定好）：val1 主要指标比基准高 0.0010 以上，并且 3 个种子都高于基准均值，才算"有用"
# 第 2 步：有用的方法各取最好的强度合起来测；第 3 步：3 个种子的概率取平均（集成），和单个模型的平均成绩比
# 只用训练集和 val1，不碰 val2 和测试集 B。输出：results/regularization/
import argparse
import json
import time

import numpy as np

from gold_dl import experiment as ex
from gold_dl.config import CFG, path
from gold_dl.evaluation import naive_probs

OUT = path("results", "regularization")
SEEDS = [42, 43, 44]
EVAL_EVERY = 100
BASE_STEPS = 2715
THRESH = 0.0010
GRID = {"dropout": [0.1, 0.2, 0.3, 0.5], "sdrop": [0.1, 0.2, 0.3], "adamw": [0.01, 0.1, 1.0],
        "l2": [1e-5, 1e-4, 1e-3], "noise": [0.05, 0.1, 0.2], "ema": [0.99, 0.999]}


def cfg_name(reg):
    return "base" if not reg else "+".join(f"{k}{v:g}" for k, v in sorted(reg.items()))


def build(name, n_feat, L, reg):
    import keras
    r = keras.regularizers.L2(reg["l2"]) if "l2" in reg else None
    layers = [keras.Input((L, n_feat))]
    if "noise" in reg:
        layers.append(keras.layers.GaussianNoise(reg["noise"]))
    if "sdrop" in reg:
        layers.append(keras.layers.SpatialDropout1D(reg["sdrop"]))
    if name == "lstm":
        layers.append(keras.layers.LSTM(64, kernel_regularizer=r, recurrent_regularizer=r))
    else:
        layers += [keras.layers.Conv1D(64, 5, activation="relu", kernel_regularizer=r),
                   keras.layers.Conv1D(64, 5, activation="relu", kernel_regularizer=r),
                   keras.layers.GlobalAveragePooling1D()]
    if "dropout" in reg:
        layers.append(keras.layers.Dropout(reg["dropout"]))
    layers += [keras.layers.Dense(18, dtype="float32", kernel_regularizer=r), keras.layers.Reshape((6, 3))]
    model = keras.Sequential(layers)
    ema = {"use_ema": True, "ema_momentum": reg["ema"]} if "ema" in reg else {}
    opt = (keras.optimizers.AdamW(1e-3, weight_decay=reg["adamw"], **ema) if "adamw" in reg
           else keras.optimizers.Adam(1e-3, **ema))
    return model, opt


def masked_ce(logits, y):
    """和 gold_dl.data_pipeline.masked_sparse_ce 相同的定义（不含 L2 惩罚项）"""
    z = logits - logits.max(-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    m = y >= 0
    return float(-np.take_along_axis(logp, np.maximum(y, 0)[..., None], -1)[..., 0][m].mean())


def run(arr, p_naive, name, reg, seed, steps=BASE_STEPS):
    import keras
    from gold_dl.data_pipeline import make_dataset, masked_sparse_ce
    from gold_dl.models.deep import xy
    cn = cfg_name(reg)
    f = OUT / "runs" / name / f"{cn}_seed{seed}.json"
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
    model, opt = build(name, arr["X_all"].shape[1], L, reg)
    model.compile(optimizer=opt, loss=masked_sparse_ce)
    curve = {"step": [], "train_running": [], "train_eval": [], "val1": []}
    best = {"val1": np.inf, "step": 0, "w": None, "logits": None}
    t0 = time.time()
    it = iter(ds_tr)
    for s0 in range(0, steps, EVAL_EVERY):
        n = min(EVAL_EVERY, steps - s0)
        losses = [float(model.train_on_batch(*next(it))) for _ in range(n)]
        w = None
        if "ema" in reg:                      # 评估用平均后的权重，评估完换回训练中的权重
            w = model.get_weights()
            model.optimizer.finalize_variable_values(model.trainable_variables)
        lg = {k: model.predict(d, verbose=0) for k, d in ds_ev.items()}
        curve["step"].append(s0 + n)
        curve["train_running"].append(float(np.mean(losses)))
        for k in ys:
            curve[k].append(masked_ce(lg[k], ys[k]))
        if curve["val1"][-1] < best["val1"]:
            best = {"val1": curve["val1"][-1], "step": s0 + n, "w": model.get_weights(), "logits": lg["val1"]}
        if w is not None:
            model.set_weights(w)
    if best["step"] == steps and steps < 4 * BASE_STEPS:   # 最低点在最后一步：没看到最低点，步数加倍重跑
        print(f"  {name} {cn} seed {seed}: best at last step {steps}, rerun with {2 * steps} steps", flush=True)
        return run(arr, p_naive, name, reg, seed, steps=2 * steps)
    rec = {"model": name, "config": cn, "reg": reg, "seed": seed, "steps": steps, "params": int(model.count_params()),
           "best_step": best["step"], "best_val1_loss": best["val1"],
           "val1_primary": float(ex.primary(best["logits"], arr["y_val1"], p_naive)),
           "seconds": time.time() - t0, "curve": curve}
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f.with_suffix(".npy"), best["logits"].astype(np.float32))   # val1 logits，第 3 步集成用（*.npy 不进 Git）
    json.dump(rec, open(f, "w"))
    print(f"[{name}] {cn} seed {seed}: best step {best['step']}/{steps} val1 loss {best['val1']:.4f} "
          f"primary {rec['val1_primary']:.4f} ({rec['seconds']:.0f}s)", flush=True)
    return rec


def judge(rs, base):
    b = np.mean([r["val1_primary"] for r in base])
    v = np.array([r["val1_primary"] for r in rs])
    d = v.mean() - b
    verdict = "有用" if d > THRESH and (v > b).all() else ("有害" if d < -THRESH else "没用")
    return d, verdict


def ensemble(arr, p_naive, name, cn):
    lg = [np.load(OUT / "runs" / name / f"{cn}_seed{s}.npy") for s in SEEDS]
    p = np.mean([np.exp(l - l.max(-1, keepdims=True)) / np.exp(l - l.max(-1, keepdims=True)).sum(-1, keepdims=True)
                 for l in lg], axis=0)
    return float(ex.primary(np.log(np.clip(p, 1e-12, 1)), arr["y_val1"], p_naive))


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--models", default="lstm,conv1d")
    args = pa.parse_args()
    arr, _ = ex.load()
    p_naive = naive_probs(arr["y_train"])
    summary = {}
    for name in args.models.split(","):
        base = [run(arr, p_naive, name, {}, s) for s in SEEDS]
        rows, best_per_method = [], {}
        for meth, vals in GRID.items():
            for v in vals:
                rs = [run(arr, p_naive, name, {meth: v}, s) for s in SEEDS]
                d, verdict = judge(rs, base)
                rows.append({"step": 1, "method": meth, "value": v, "config": cfg_name({meth: v}), "delta": d, "verdict": verdict,
                             "mean": float(np.mean([r["val1_primary"] for r in rs]))})
                if verdict == "有用" and (meth not in best_per_method or d > best_per_method[meth][1]):
                    best_per_method[meth] = (v, d)
        # 第 2 步：有用的方法（至少 2 种）各取最好的强度合起来
        if len(best_per_method) >= 2:
            combo = {m: v for m, (v, _) in best_per_method.items()}
            rs = [run(arr, p_naive, name, combo, s) for s in SEEDS]
            d, verdict = judge(rs, base)
            best_single = max(d for _, d in best_per_method.values())
            rows.append({"step": 2, "method": "combo", "value": None, "config": cfg_name(combo), "delta": d, "verdict": verdict,
                         "beats_best_single_by": d - best_single, "mean": float(np.mean([r["val1_primary"] for r in rs]))})
        # 第 3 步：集成（基准 + 第 1 步里单独最好的设置）
        cands = ["base"] + ([max(rows, key=lambda r: r["delta"])["config"]] if rows else [])
        ens = {}
        for cn in dict.fromkeys(cands):
            single = [json.load(open(OUT / "runs" / name / f"{cn}_seed{s}.json"))["val1_primary"] for s in SEEDS]
            ens[cn] = {"ensemble_of_3": ensemble(arr, p_naive, name, cn), "single_mean": float(np.mean(single))}
        summary[name] = {"base_mean": float(np.mean([r["val1_primary"] for r in base])),
                         "base_sd": float(np.std([r["val1_primary"] for r in base], ddof=1)), "rows": rows, "ensemble": ens}
        print(json.dumps(summary[name], ensure_ascii=False, indent=1, default=float), flush=True)
    json.dump(summary, open(OUT / "summary.json", "w"), ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
