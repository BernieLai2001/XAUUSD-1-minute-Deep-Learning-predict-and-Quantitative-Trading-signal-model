# 本机运行：从 gold_build_long 的 model_arrays.npz 做 H200 包里的数据（只含训练集和 val1）
#   val1 = 验证集按 CME 交易日的前一半（gold_dl.experiment.load）；val2、测试集不放进包里
#   long7：7 个长历史特征（算法照抄 scripts/8_tuning/early/features/build_long.py）：中间价去掉换月跳空后，
#     过去 240 / 480 / 1380 / 4140 / 6900 行的涨跌，现在处在过去 1380 / 6900 行高低区间的位置；
#     用训练样本的均值和标准差标准化，空值（数据开头不够长的）填 0
#   X_all 只保留到 val1 最后一个样本那一行
#   用法：GOLD_DL_ROOT=~/Desktop/gold_build_long PYTHONPATH=~/Desktop/project/src python tools/make_package_data.py
from pathlib import Path

import numpy as np
import pandas as pd

from gold_dl import experiment as ex
from gold_dl.config import path

OUT = Path(__file__).resolve().parents[1] / "data" / "arrays_train_val1.npz"
arr, days = ex.load()

q = pd.read_parquet(path("processed", "GC_quote_1min.parquet"), columns=["bid_close", "ask_close", "instrument_id"]).dropna()
lm = np.log((q.bid_close + q.ask_close) / 2)
r = lm.diff().values
r[0] = 0
r[(q.instrument_id.diff() != 0).values] = 0
P = pd.Series(np.cumsum(r), index=q.index)
p = P.reindex(pd.to_datetime(arr["time_ns"]), method="ffill").values
N = len(p)


def past(K):
    o = np.full(N, np.nan)
    o[K:] = p[K:] - p[:-K]
    return o


s = pd.Series(p)
feats = {f"ret_{K}": past(K) for K in [240, 480, 1380, 4140, 6900]}
for K in [1380, 6900]:
    lo, hi = s.rolling(K, min_periods=K).min().values, s.rolling(K, min_periods=K).max().values
    feats[f"pos_{K}"] = (p - lo) / np.maximum(hi - lo, 1e-9)
F = np.column_stack(list(feats.values()))
tr = arr["end_train"]
mu, sd = np.nanmean(F[tr], 0), np.nanstd(F[tr], 0)
long7 = np.nan_to_num((F - mu) / sd).astype(np.float32)

last = int(arr["end_val1"].max()) + 1
assert arr["end_train"].max() < arr["end_val1"].min()
out = {"X_all": arr["X_all"][:last], "long7": long7[:last], "long7_names": np.array(list(feats)),
       "feature_names": arr["feature_names"], "head_names": arr["head_names"], "time_ns": arr["time_ns"][:last],
       "time_zone": arr["time_zone"],
       "end_train": arr["end_train"], "y_train": arr["y_train"], "end_val1": arr["end_val1"], "y_val1": arr["y_val1"]}
OUT.parent.mkdir(parents=True, exist_ok=True)
np.savez(OUT, **out)
print("X_all", out["X_all"].shape, "train", len(out["end_train"]), "val1", len(out["end_val1"]),
      "val1 days", len(days[0]), days[0][0], "→", days[0][-1], "| saved", OUT, f"{OUT.stat().st_size / 1e6:.0f} MB")
print("long7 finite share on train rows:", {k: round(float(np.isfinite(v[tr]).mean()), 3) for k, v in feats.items()})
