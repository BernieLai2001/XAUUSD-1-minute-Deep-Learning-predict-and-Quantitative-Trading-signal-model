# 本机运行：做 M6 测试集评估用的集群数据包（训练集、整个验证集、测试集）
#   和 make_package_data.py 的区别：X_all、long7 保留全部行；加上 end_val / y_val / val_half1（验证集前一半 = val1）和 end_test / y_test
#   long7 的算法和 make_package_data.py 完全相同（标准化只用训练样本的均值和标准差）；
#   做完后核对：前一段必须和训练时用的 data/arrays_train_val1.npz 完全一样
#   用法：GOLD_DL_ROOT=~/Desktop/project/数据构建/gold_build_long PYTHONPATH=~/Desktop/project/src python tools/make_package_m6.py
from pathlib import Path

import numpy as np
import pandas as pd

from gold_dl import experiment as ex
from gold_dl.config import path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "data" / "arrays_m6_full.npz"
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

out = {"X_all": arr["X_all"], "long7": long7, "long7_names": np.array(list(feats)),
       "feature_names": arr["feature_names"], "head_names": arr["head_names"], "time_ns": arr["time_ns"],
       "time_zone": arr["time_zone"], "end_train": arr["end_train"], "y_train": arr["y_train"],
       "end_val": arr["end_val"], "y_val": arr["y_val"], "val_half1": arr["val_half1"],
       "end_test": arr["end_test"], "y_test": arr["y_test"]}

# 核对：和训练时的包前一段完全一样
old = np.load(HERE / "data" / "arrays_train_val1.npz")
n = len(old["time_ns"])
assert np.array_equal(old["time_ns"], out["time_ns"][:n])
assert np.array_equal(old["X_all"], out["X_all"][:n])
assert np.array_equal(old["long7"], out["long7"][:n]), float(np.abs(old["long7"] - out["long7"][:n]).max())
assert np.array_equal(old["end_val1"], out["end_val"][out["val_half1"]])
assert out["end_val"].max() < out["end_test"].min()
np.savez(OUT, **out)
print("X_all", out["X_all"].shape, "train", len(tr), "val", len(out["end_val"]), "(val1", int(out["val_half1"].sum()), ")",
      "test", len(out["end_test"]), "| saved", OUT, f"{OUT.stat().st_size / 1e6:.0f} MB")
