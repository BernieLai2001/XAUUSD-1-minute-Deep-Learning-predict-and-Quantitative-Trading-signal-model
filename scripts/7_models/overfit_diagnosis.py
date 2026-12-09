# 过拟合原因诊断（M4 之后、M5 之前）：7 个测试，每个测试只改一样东西，其余与 M4 的单层 LSTM 相同
#   python scripts/7_models/overfit_diagnosis.py --test 1|2|3|4|5|6a|6b|7|all
# 共同设置：单层 LSTM（默认 64 个单元、不加 dropout）、Adam、批量 256、屏蔽空标签的交叉熵、种子 42 / 43 / 44；
#   不用早停，固定训练步数，每 100 步在验证集前一半（val1）和一个固定的训练集抽样（2.4 万个样本）上各算一次损失，
#   记下 val1 损失最低的那一步，恢复那一步的权重，在 val1 上算主要指标（6 个头 log-loss 相对朴素基准的平均改进）
#   朴素基准始终用完整训练集的类别比例，所以不同测试之间可以直接比较
# 只用训练集和 val1；val2、测试集、测试集 B 都不用
#   测试 1 数据量：训练集最近的 25% / 50% / 75% / 100%；LightGBM（M4 最终设置，lags7）也跑同样 4 组
#   测试 2 样本重叠：每隔 k 个样本取 1 个，k = 1 / 5 / 15 / 60
#   测试 3 模型大小：LSTM 单元数 8 / 16 / 32 / 64
#   测试 4 学习率：1e-3 / 3e-4 / 1e-4（训练步数按学习率放大，保证学习率小的也有足够步数）
#   测试 5 记忆噪声：6 个头的标签一起按时间整体平移 4 周（末尾绕回开头），空标签留在原位
#   测试 6a 同期留出：训练集最后 15 个交易日作为内部验证集，之前 60 分钟不用
#   测试 6b 对抗验证：LightGBM 区分"训练期 vs val1"的样本，按交易日分 5 折算 AUC；对照组为"训练集前段 vs 训练集最后 19 个交易日"
#   测试 7 特征分组：每次去掉一组特征（按 M3 的特征分类）
# 基准设置（100% 数据、64 个单元、学习率 1e-3、真实标签、全部特征）是测试 1–5 共用的同一次训练，存在 runs/base/
# 输出：results/overfit_diagnosis/runs/<测试>/<设置>_seed<种子>.json（曲线和结果），results/overfit_diagnosis/summary.csv
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from gold_dl import experiment as ex
from gold_dl.config import CFG, path
from gold_dl.evaluation import naive_probs
from gold_dl.timeutil import trade_date

OUT = path("results", "overfit_diagnosis")
SEEDS = CFG["training"]["seeds"]
EVAL_EVERY = 100
BASE_STEPS = 2715                     # = 3 个 epoch × 905 步（完整训练集、批量 256）
BASE = {"units": 64, "lr": 1e-3, "steps": BASE_STEPS}
GROUPS = {"price_change": ["d_open", "d_high", "d_low", "d_close"],
          "trend": ["ma_dist_15", "ma_dist_60", "ma_dist_240", "er_15", "er_60"],
          "momentum": ["ret_5", "ret_15", "ret_60", "rsi_14"],
          "volatility": ["atr_rel", "vol_ratio_5_60"],
          "order_flow": ["delta_ratio_1", "delta_ratio_5", "delta_ratio_15", "book_imb", "ofi_depth_adj"],
          "liquidity": ["spread_atr", "relvol_60"],
          "time": ["tod_sin", "tod_cos", "dow_mon", "dow_tue", "dow_wed", "dow_thu", "dow_fri",
                   "sess_london", "sess_ny", "sess_overlap", "sess_asia"]}


def days_of(arr, end):
    return np.asarray(trade_date(pd.DatetimeIndex(arr["time_ns"][end])))


def run_lstm(arr, p_naive, test, cfg_name, seed, end_tr, y_tr, units=64, lr=1e-3, steps=BASE_STEPS, cols=None,
             extra_eval=None):
    import keras
    import tensorflow as tf
    from gold_dl.data_pipeline import make_dataset, masked_sparse_ce
    from gold_dl.models.deep import xy
    f = OUT / "runs" / test / f"{cfg_name}_seed{seed}.json"
    if f.exists():
        return json.load(open(f))
    keras.utils.set_random_seed(seed)
    L = CFG["pipeline"]["lookback"]
    X = arr["X_all"] if cols is None else arr["X_all"][:, cols]
    rng = np.random.default_rng(seed)
    ev_idx = np.sort(rng.choice(len(end_tr), min(24000, len(end_tr)), replace=False))
    a = {"X_all": X, "end_train": end_tr, "y_train": y_tr, "end_trev": end_tr[ev_idx], "y_trev": y_tr[ev_idx],
         "end_val1": arr["end_val1"], "y_val1": arr["y_val1"]}
    evs = {"train_eval": "trev", "val1": "val1"}
    if extra_eval:
        for k, (e, y) in extra_eval.items():
            a[f"end_{k}"], a[f"y_{k}"] = e, y
            evs[k] = k
    ds_tr = xy(make_dataset(a, "train", seed=seed)).repeat()
    ds_ev = {k: xy(make_dataset(a, s, batch=1024)).cache() for k, s in evs.items()}
    model = keras.Sequential([keras.Input((L, X.shape[1])), keras.layers.LSTM(units),
                              keras.layers.Dense(18, dtype="float32"), keras.layers.Reshape((6, 3))])
    model.compile(optimizer=keras.optimizers.Adam(lr), loss=masked_sparse_ce)
    curve = {"step": [], "train_running": [], **{k: [] for k in evs}}
    best = {"val1": np.inf, "step": 0, "w": None}
    t0 = time.time()
    it = iter(ds_tr)                  # 一个持续的迭代器：每个 epoch 重新打乱，不会每次评估后从头开始
    for s0 in range(0, steps, EVAL_EVERY):
        n = min(EVAL_EVERY, steps - s0)
        losses = [float(model.train_on_batch(*next(it))) for _ in range(n)]
        curve["step"].append(s0 + n)
        curve["train_running"].append(float(np.mean(losses)))
        for k, d in ds_ev.items():
            curve[k].append(float(model.evaluate(d, verbose=0)))
        if curve["val1"][-1] < best["val1"]:
            best = {"val1": curve["val1"][-1], "step": s0 + n, "w": model.get_weights()}
    model.set_weights(best["w"])
    lv1 = model.predict(ds_ev["val1"], verbose=0)
    rec = {"test": test, "config": cfg_name, "seed": seed, "n_train": int(len(end_tr)), "units": units, "lr": lr,
           "steps": steps, "n_features": int(X.shape[1]), "params": int(model.count_params()),
           "best_step": best["step"], "best_val1_loss": best["val1"],
           "passes_at_best": best["step"] * 256 / len(end_tr),   # 到最好那一步时，每个训练样本平均被看过几次
           "val1_primary": float(ex.primary(lv1, arr["y_val1"], p_naive)), "seconds": time.time() - t0, "curve": curve}
    f.parent.mkdir(parents=True, exist_ok=True)
    json.dump(rec, open(f, "w"))
    print(f"[{test}] {cfg_name} seed {seed}: n={len(end_tr)} best step {best['step']} val1 loss {best['val1']:.4f} "
          f"primary {rec['val1_primary']:.4f} ({rec['seconds']:.0f}s)", flush=True)
    return rec


def run_lgbm_fraction(arr, p_naive, frac, seed, tabs):
    from gold_dl.models import lgbm as M
    f = OUT / "runs" / "1" / f"lgbm_frac{int(frac * 100)}_seed{seed}.json"
    if f.exists():
        return json.load(open(f))
    best = [json.loads(l) for l in open(path("results", "m4") / "runs.jsonl")
            if '"model": "lgbm"' in l and '"stage": "final"' in l][0]["params"]
    n = int(round(len(arr["end_train"]) * frac))
    t0 = time.time()
    models, info = M.fit_heads(tabs["train"][-n:], arr["y_train"][-n:], tabs["val1"], arr["y_val1"], best, seed)
    rec = {"test": "1", "config": f"lgbm_frac{int(frac * 100)}", "seed": seed, "n_train": n, "params": best,
           "best_iterations": [i["best_iteration"] for i in info],
           "val1_primary": float(ex.primary(M.predict_logits(models, tabs["val1"]), arr["y_val1"], p_naive)),
           "seconds": time.time() - t0}
    f.parent.mkdir(parents=True, exist_ok=True)
    json.dump(rec, open(f, "w"))
    print(f"[1] lgbm frac {frac} seed {seed}: primary {rec['val1_primary']:.4f} trees {rec['best_iterations']} "
          f"({rec['seconds']:.0f}s)", flush=True)
    return rec


def shifted_labels(arr, weeks=4):
    """6 个头一起按时间整体平移 weeks 周（循环）；原来为空的仍为空，平移过来是空的也记为空"""
    t = arr["time_ns"][arr["end_train"]]
    k = int(np.searchsorted(t, t[0] + np.int64(weeks * 7 * 86400 * 1e9)))
    y0 = arr["y_train"]
    y = np.roll(y0, -k, axis=0)
    y[y0 < 0] = -1
    return y, k


def adversarial(arr):
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    X = arr["X_all"]
    names = list(arr["feature_names"])
    tr, v1 = arr["end_train"], arr["end_val1"]
    d_tr = days_of(arr, tr)
    late_days = np.unique(d_tr)[-19:]                     # 对照组：训练集最后 19 个交易日（与 val1 天数相同）
    late = np.isin(d_tr, late_days)
    out = {}
    for name, a_end, b_end in [("train_vs_val1", tr[~late], v1), ("control_early_vs_late_train", tr[~late], tr[late])]:
        rows = np.r_[a_end, b_end]
        lab = np.r_[np.zeros(len(a_end)), np.ones(len(b_end))]
        days = days_of(arr, rows)
        ud = np.unique(days)
        rng = np.random.default_rng(42)
        fold_of_day = dict(zip(ud, rng.permutation(len(ud)) % 5))
        fold = np.array([fold_of_day[d] for d in days])
        pred = np.zeros(len(rows))
        gain = np.zeros(X.shape[1])
        w = np.where(lab == 1, (lab == 0).sum() / (lab == 1).sum(), 1.0)   # 两类权重相等
        for k in range(5):
            m = fold != k
            b = lgb.train({"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 500,
                           "feature_fraction": 0.7, "bagging_fraction": 0.7, "bagging_freq": 1, "verbose": -1, "seed": 42},
                          lgb.Dataset(X[rows[m]], lab[m], weight=w[m]), 200)
            pred[~m] = b.predict(X[rows[~m]])
            gain += b.feature_importance("gain")
        auc = float(roc_auc_score(lab, pred, sample_weight=w))
        top = sorted(zip(names, gain / gain.sum()), key=lambda z: -z[1])[:8]
        out[name] = {"auc": auc, "n_a": int(len(a_end)), "n_b": int(len(b_end)), "top_features": [[n, float(g)] for n, g in top]}
        print(f"[6b] {name}: AUC {auc:.3f}; top {[n for n, _ in top[:5]]}", flush=True)
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / "runs" / "6b_adversarial.json", "w"), indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="all")
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    args = ap.parse_args()
    from gold_dl.models.deep import hardware
    print("hardware:", hardware(), flush=True)
    arr, _ = ex.load()
    p_naive = naive_probs(arr["y_train"])
    E, Y = arr["end_train"], arr["y_train"]
    tests = ["1", "2", "3", "4", "5", "6a", "6b", "7"] if args.test == "all" else [args.test]
    for test in tests:
        for seed in args.seeds:
            if test == "1":
                for frac in [0.25, 0.5, 0.75, 1.0]:
                    n = int(round(len(E) * frac))
                    run_lstm(arr, p_naive, *(("base", "base") if frac == 1.0 else ("1", f"frac{int(frac * 100)}")), seed, E[-n:], Y[-n:])
            elif test == "2":
                for k in [1, 5, 15, 60]:
                    run_lstm(arr, p_naive, *(("base", "base") if k == 1 else ("2", f"every{k}")), seed, E[::k], Y[::k])
            elif test == "3":
                for u in [8, 16, 32, 64]:
                    run_lstm(arr, p_naive, *(("base", "base") if u == 64 else ("3", f"units{u}")), seed, E, Y, units=u)
            elif test == "4":
                for lr, steps in [(1e-3, BASE_STEPS), (3e-4, 3 * BASE_STEPS), (1e-4, 6 * BASE_STEPS)]:
                    run_lstm(arr, p_naive, *(("base", "base") if lr == 1e-3 else ("4", f"lr{lr:g}")), seed, E, Y, lr=lr, steps=steps)
            elif test == "5":
                ys, k = shifted_labels(arr)
                run_lstm(arr, p_naive, "base", "base", seed, E, Y)
                run_lstm(arr, p_naive, "5", f"shift4w_{k}", seed, E, ys)
            elif test == "6a":
                d = days_of(arr, E)
                inner_days = np.unique(d)[-15:]
                inner = np.isin(d, inner_days)
                t_in = arr["time_ns"][E[inner]].min()
                keep = (~inner) & (arr["time_ns"][E] < t_in - np.int64(60 * 60 * 1e9))
                run_lstm(arr, p_naive, "6a", "inner15d", seed, E[keep], Y[keep],
                         extra_eval={"inner": (E[inner], Y[inner])})
            elif test == "7":
                names = list(arr["feature_names"])
                for g, cols in GROUPS.items():
                    keep = [i for i, n in enumerate(names) if n not in cols]
                    run_lstm(arr, p_naive, "7", f"drop_{g}", seed, E, Y, cols=keep)
        if test == "1":
            from gold_dl.models.tabular import make_tabular, LAG_SETS
            tabs = {s: make_tabular(arr["X_all"], arr[f"end_{s}"], LAG_SETS["lags7"]) for s in ["train", "val1"]}
            for seed in args.seeds:
                for frac in [0.25, 0.5, 0.75, 1.0]:
                    run_lgbm_fraction(arr, p_naive, frac, seed, tabs)
        if test == "6b":
            adversarial(arr)
    rows = []
    for f in sorted((OUT / "runs").glob("*/*.json")):
        r = json.load(open(f))
        rows.append({k: v for k, v in r.items() if k not in ("curve", "params", "best_iterations")})
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)


if __name__ == "__main__":
    main()
