# 选主要指标用的"真实的预测"（M4规划.docx 2.1.5 第 1 步）：训练集内部按时间切成前后两段，用固定、不调参的设置训练，
# 在后一段上保存预测。这里的预测只用来检验候选指标，不参与 M4 的任何模型选择，也不用验证集和测试集
#   python scripts/7_models/metric_selection_train.py      （训练环境 envs/tf）
# 切分：后一段 = 训练集最后 19 个交易日（与验证集前一半天数相同）；前一段 = 其余样本中，窗口最后一分钟早于后一段第一个
#   样本 60 分钟以上的（隔离 60 分钟 = 最长持有期，前一段的标签不会用到后一段的价格）
# 标准化：特征按前一段重新做 z-score（M3 的标准化用了整个训练集，含后一段）；
#   长尾截断的 1% / 99% 阈值是 M3 在整个训练集上定的，已截断的值无法还原，没有重算（只影响极端值，影响很小）
# 固定设置（实验之前写下，见 SETTINGS，同时存到 results/m4/metric_selection/settings.json）
# 输出：results/m4/metric_selection/preds/<模型>_seed<种子>.npz（后一段的原始 logits、标签、时间），split.json
import json
import os
import time

import numpy as np
import pandas as pd

from gold_dl.config import CFG, path
from gold_dl.timeutil import trade_date

OUT = path("results", "m4") / "metric_selection"
PRED = OUT / "preds"
SEEDS = [42, 43, 44]
SETTINGS = {
    "split": {"late_trading_days": 19, "gap_min": 60, "restandardize_on_early": True, "winsor_thresholds": "M3, full training set"},
    "naive": {"note": "class shares of each head on the early segment"},
    "logreg": {"input": "lags7 (231 columns, same as M4)", "penalty": "l2", "C": 1.0, "solver": "lbfgs", "max_iter": 2000,
               "note": "scikit-learn default C and penalty; deterministic, one run"},
    "lgbm": {"input": "lags7", "objective": "multiclass", "learning_rate": 0.1, "num_leaves": 31, "num_trees": 100,
             "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.8, "other": "LightGBM defaults",
             "early_stopping": False, "seeds": SEEDS},
    "deep": {"models": ["conv1d", "conv1d_do02", "lstm", "lstm_do02"], "architecture": "same as M4", "dropout": {"_do02": 0.2},
             "epochs": 5, "early_stopping": False, "optimizer": "Adam", "learning_rate": CFG["training"]["learning_rate"],
             "batch_size": CFG["pipeline"]["batch_size"], "lookback": CFG["pipeline"]["lookback"], "seeds": SEEDS},
}

if __name__ == "__main__":
    PRED.mkdir(parents=True, exist_ok=True)
    json.dump({**SETTINGS, "written_at": time.strftime("%Y-%m-%d %H:%M:%S")}, open(OUT / "settings.json", "w"), indent=1)

    A = dict(np.load(path("model_arrays"), allow_pickle=False))
    end, Y = A["end_train"], A["y_train"]
    t_end = pd.DatetimeIndex(A["time_ns"][end])
    days = np.asarray(trade_date(t_end))
    late_days = np.sort(np.unique(days))[-SETTINGS["split"]["late_trading_days"]:]
    late = np.isin(days, late_days)
    t_late0 = t_end[late].min()
    early = ~late & (t_end < t_late0 - pd.Timedelta(minutes=SETTINGS["split"]["gap_min"]))
    print(f"early {early.sum():,} samples, {len(np.unique(days[early]))} days | gap removed {(~late & ~early).sum()} | "
          f"late {late.sum():,} samples, {len(late_days)} days, from {t_late0}")

    # 重新标准化：用前一段样本覆盖到的特征行（含回看窗口）算均值和标准差
    L = CFG["pipeline"]["lookback"]
    rows = np.unique((end[early][:, None] + np.arange(-L + 1, 1)[None]).ravel())
    m, s = A["X_all"][rows].mean(0), A["X_all"][rows].std(0)
    s = np.where(s > 0, s, 1.0)
    X = ((A["X_all"] - m) / s).astype(np.float32)
    arr = {"X_all": X, "end_train": end[early], "y_train": Y[early], "end_late": end[late], "y_late": Y[late]}
    json.dump({"late_days": [str(d) for d in late_days], "n_early": int(early.sum()), "n_late": int(late.sum()),
               "n_gap": int((~late & ~early).sum()), "late_start": str(t_late0)}, open(OUT / "split.json", "w"), indent=1)

    def save(name, seed, logits, secs):
        np.savez_compressed(PRED / f"{name}_seed{seed}.npz", logits=logits.astype(np.float32), y=arr["y_late"],
                            time_ns=A["time_ns"][arr["end_late"]], seconds=secs)
        print(f"saved {name} seed {seed} ({secs:.0f}s)", flush=True)

    # 朴素模型
    pi = np.stack([np.bincount(y[y >= 0], minlength=3) / (y >= 0).sum() for y in arr["y_train"].T])
    save("naive", 0, np.log(np.broadcast_to(pi, (late.sum(), 6, 3))), 0)

    from gold_dl.models.tabular import LAG_SETS, make_tabular
    Xtr, Xla = make_tabular(X, arr["end_train"], LAG_SETS["lags7"]), make_tabular(X, arr["end_late"], LAG_SETS["lags7"])

    # 逻辑回归
    from gold_dl.models import logreg
    t0 = time.time()
    models, info = logreg.fit_heads(Xtr, arr["y_train"], 1.0, "l2")
    print("logreg converged:", [i["converged"] for i in info])
    save("logreg", 0, logreg.predict_logits(models, Xla), time.time() - t0)

    # LightGBM：固定 100 棵树，不早停
    import lightgbm as lgb
    P = SETTINGS["lgbm"]
    for seed in SEEDS:
        t0 = time.time(); out = []
        for j in range(6):
            mj = arr["y_train"][:, j] >= 0
            b = lgb.train({"objective": "multiclass", "num_class": 3, "learning_rate": P["learning_rate"],
                           "num_leaves": P["num_leaves"], "bagging_fraction": P["bagging_fraction"],
                           "bagging_freq": P["bagging_freq"], "feature_fraction": P["feature_fraction"],
                           "seed": seed, "verbose": -1, "num_threads": 12},
                          lgb.Dataset(Xtr[mj], arr["y_train"][mj, j]), P["num_trees"])
            out.append(b.predict(Xla))
        save("lgbm", seed, np.log(np.clip(np.stack(out, 1), 1e-12, 1)), time.time() - t0)

    # 深度模型：固定 5 个 epoch，不早停，不用验证集
    import keras
    from gold_dl.data_pipeline import make_dataset, masked_sparse_ce
    from gold_dl.models.deep import build, hardware, xy
    print("hardware:", hardware())
    D = SETTINGS["deep"]
    for name in D["models"]:
        base, do = name.replace("_do02", ""), (0.2 if name.endswith("_do02") else 0.0)
        for seed in SEEDS:
            keras.utils.set_random_seed(seed)
            t0 = time.time()
            model = build(base, X.shape[1], L, dropout=do)
            model.compile(optimizer=keras.optimizers.Adam(D["learning_rate"]), loss=masked_sparse_ce)
            model.fit(xy(make_dataset(arr, "train", seed=seed)), epochs=D["epochs"], verbose=2)
            save(name, seed, model.predict(xy(make_dataset(arr, "late")), verbose=0), time.time() - t0)
    print("done")
