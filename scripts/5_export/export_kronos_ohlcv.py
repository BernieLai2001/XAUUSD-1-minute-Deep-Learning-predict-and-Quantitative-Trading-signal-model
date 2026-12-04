# 给 Kronos 导出原始 K 线：和 model_arrays.npz 的 X_all 逐行对齐（同样的行、同样的时间），样本的窗口按 end_* 行号切
# 输入：features/features_1min_scaled.parquet（raw_open / raw_high / raw_low / raw_close，补出的分钟已按收盘价补齐）、
#      GC_processed/GC_1min_orderflow.csv（成交量；补出的分钟成交量 = 0，和 build_features.py 一致）
# 输出：model_data/kronos_ohlcv.npz
#   ohlcva：全部行 × 6 列 [open, high, low, close, volume, amount]，float32；amount = volume × 四个价格的均值（Kronos 自己的补法）
#   stamp：全部行 × 5 列 [minute, hour, weekday, day, month]（北京时间，和项目其他时间一致），float32
#   time_ns：和 model_arrays.npz 的 time_ns 相同，用来核对对齐
# 标准化不在这里做：Kronos 按每个窗口自己的均值和标准差标准化（只用窗口内的 60 分钟，不看未来），见 gold_dl/models/kronos_head.py
import numpy as np
import pandas as pd

from gold_dl.config import path

f = pd.read_parquet(path("features", "features_1min_scaled.parquet"), columns=["raw_open", "raw_high", "raw_low", "raw_close"])
of = pd.read_csv(path("processed", "GC_1min_orderflow.csv"), index_col="datetime", parse_dates=True, usecols=["datetime", "volume"])
vol = of["volume"][~of.index.duplicated()].reindex(f.index).fillna(0).to_numpy(np.float64)
px = f[["raw_open", "raw_high", "raw_low", "raw_close"]].to_numpy(np.float64)
assert np.isfinite(px).all()
ohlcva = np.column_stack([px, vol, vol * px.mean(axis=1)]).astype(np.float32)
idx = f.index
stamp = np.column_stack([idx.minute, idx.hour, idx.weekday, idx.day, idx.month]).astype(np.float32)

arr = np.load(path("model_arrays"))
assert np.array_equal(arr["time_ns"], idx.asi8), "features 和 model_arrays 的行不一致：先重跑 export_model_arrays.py"
print("rows", len(idx), "| minutes with volume 0:", int((vol == 0).sum()))
np.savez(path("model_data", "kronos_ohlcv.npz"), ohlcva=ohlcva, stamp=stamp, time_ns=idx.asi8)
print("saved", path("model_data", "kronos_ohlcv.npz"))
