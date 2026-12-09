# 7 个长历史特征（2026-12-04 重新算一遍，算法照抄 12-01 的 whypoor/step6_build.py，只保留特征部分）
#   从中间价算"去掉换月跳空"的价格序列，再按 X_all 的行（≈ 交易分钟）算：
#     过去 K 行的涨跌：K = 240（4 小时）、480（8 小时）、1380（≈ 1 个交易日）、4140（≈ 3 天）、6900（≈ 5 天）
#     现在处在过去 1 天 / 5 天高低区间的什么位置（0 = 最低，1 = 最高）
#   只用第 t 分钟收盘及以前的价格，不看未来
#   最后和 12-01 存下的 long.npz 比，应完全一样
from pathlib import Path as _Path  # 仓库里的相对位置（调参时这里写的是本机临时文件夹的绝对路径）
_TUNE = _Path(__file__).resolve().parents[2]   # scripts/8_tuning
_ROOT = _TUNE.parents[1]   # 项目根目录
import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = Path(str(_ROOT))
OLD = Path(str(_TUNE / "early" / "features" / "long.npz"))

a = np.load(PROJ / "model_data/model_arrays.npz", allow_pickle=False)
q = pd.read_parquet(PROJ / "GC_processed/GC_quote_1min.parquet", columns=["bid_close", "ask_close", "instrument_id"]).dropna()
lm = np.log((q.bid_close + q.ask_close) / 2)
r = lm.diff().values
r[0] = 0
r[(q.instrument_id.diff() != 0).values] = 0          # 换月那一分钟的跳空不算涨跌
P = pd.Series(np.cumsum(r), index=q.index)
t = pd.to_datetime(a["time_ns"])
p = P.reindex(t, method="ffill").values               # 每一行（第 t 分钟收盘）的价格
N = len(p)


def past(K):
    out = np.full(N, np.nan)
    out[K:] = p[K:] - p[:-K]
    return out


s = pd.Series(p)
feats = {f"ret_{K}": past(K) for K in [240, 480, 1380, 4140, 6900]}
for K in [1380, 6900]:
    lo, hi = s.rolling(K, min_periods=K).min().values, s.rolling(K, min_periods=K).max().values
    feats[f"pos_{K}"] = (p - lo) / np.maximum(hi - lo, 1e-9)
F = np.column_stack(list(feats.values())).astype(np.float32)
np.savez(HERE / "long.npz", names=np.array(list(feats)), F=F)
print("rows", N, "X_all rows", len(a["X_all"]), "| share finite on train rows:",
      {k: f"{np.isfinite(v[a['end_train']]).mean():.3f}" for k, v in feats.items()})
if OLD.exists():
    o = np.load(OLD)
    same = list(o["names"]) == list(feats) and np.array_equal(o["F"], F, equal_nan=True)
    print("same as 12-01 long.npz:", same)
