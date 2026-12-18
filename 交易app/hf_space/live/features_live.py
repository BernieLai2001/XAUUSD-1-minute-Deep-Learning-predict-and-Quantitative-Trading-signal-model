# 实盘特征：从 1 分钟 K 线算出实盘版 CNN-BiLSTM 用的 50 个特征（已做长尾处理和标准化），算法与训练时完全相同
#   对照：scripts/3_features/build_features.py（特征定义、补值、换月复权、窗口断点）
#         scripts/3_features/transform_tail_features.py（取对数 + 缩尾）、standardize_features.py（z-score）
#   参数：全部来自 4 年训练数据（数据构建/gold_build_long/features/ 的 tail_transform_params.csv、scaler_params.csv），
#         宏观数据来自 paths.macro（FRED CSV），实盘时要每天更新
#   不用的 6 个特征：delta_ratio_1/5/15、book_imb、ofi_depth_adj、spread_atr（IBKR 给不出逐笔成交方向和每次报价变化）
#   输入：bars = DataFrame，索引 = 不带时区的 UTC 分钟开始时间，列 open, high, low, close, volume, instrument_id
#   输出：DataFrame（索引同上，含补出的分钟），列 = FEATURES（50 个，模型输入顺序）+ seg_id + is_filled
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
BUILD = ROOT / "数据构建" / "gold_build_long"

TZ = "UTC"                 # 4 年数据的本地时区（config.yaml data.time_zone）
TICK = 0.1
MAX_FILL_GAP = 30
ATR_N = 14
LOG_THEN_CLIP = ["relvol_60", "atr_rel", "vol_ratio_5_60"]          # spread_atr 不用
CLIP_ONLY = ["d_open", "d_high", "d_low"]                           # ofi_depth_adj 不用
KEEP_AS_IS = ["dow_mon", "dow_tue", "dow_wed", "dow_thu", "dow_fri", "sess_london", "sess_ny", "sess_overlap",
              "sess_asia", "tod_sin", "tod_cos"]
DROP = ["delta_ratio_1", "delta_ratio_5", "delta_ratio_15", "book_imb", "ofi_depth_adj", "spread_atr"]
ALL56 = ["d_open", "d_high", "d_low", "d_close", "ma_dist_15", "ma_dist_60", "ma_dist_240", "er_15", "er_60",
         "ret_5", "ret_15", "ret_60", "rsi_14", "atr_rel", "vol_ratio_5_60", "delta_ratio_1", "delta_ratio_5",
         "delta_ratio_15", "book_imb", "ofi_depth_adj", "spread_atr", "tod_sin", "tod_cos", "dow_mon", "dow_tue",
         "dow_wed", "dow_thu", "dow_fri", "sess_london", "sess_ny", "sess_overlap", "sess_asia", "relvol_60",
         "m_dgs2", "m_dgs2_d1", "m_dgs2_d5", "m_real2", "m_real2_d1", "m_real2_d5", "m_dgs5", "m_dgs5_d1",
         "m_dgs5_d5", "m_real5", "m_real5_d1", "m_real5_d5", "m_dgs10", "m_dgs10_d1", "m_dgs10_d5", "m_real10",
         "m_real10_d1", "m_real10_d5", "m_gvz", "m_gvz_d1", "m_gvz_d5", "m_debt_gdp", "m_debt_gdp_dq"]
FEATURES = [f for f in ALL56 if f not in DROP]          # 与 cbl_live.py 相同的顺序（训练数组的列顺序去掉 6 个）
assert len(FEATURES) == 50


def _atr(h, l, c, n):
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def _safe_div(a, b, fill):
    b = b.replace(0, np.nan)
    return (a / b).replace([np.inf, -np.inf], np.nan).fillna(fill)


def _to(idx, tz):
    return idx.tz_localize(TZ).tz_convert(tz)


def _trade_date(idx):
    return (_to(idx, "America/Chicago") + pd.Timedelta(hours=7)).tz_localize(None).normalize()


def load_params(build=BUILD):
    tail = pd.read_csv(build / "features" / "tail_transform_params.csv", index_col="feature")
    sc = pd.read_csv(build / "features" / "scaler_params.csv", index_col="feature")
    return tail, sc


def raw_features(bars, macro_dir=BUILD / "macro"):
    """未处理的特征（与 features_1min.parquet 同口径）"""
    of = bars[bars["volume"] > 0].sort_index()[["open", "high", "low", "close", "volume", "instrument_id"]].copy()
    # 盘中缺失分钟补值：同一合约、间隔 2–30 分钟
    gap = of.index.to_series().diff().dt.total_seconds().div(60)
    same = of["instrument_id"].eq(of["instrument_id"].shift())
    ends = of.index[(gap >= 2) & (gap <= MAX_FILL_GAP) & same]
    fill = pd.DatetimeIndex(np.concatenate(
        [pd.date_range(t - pd.Timedelta(minutes=int(k) - 1), t - pd.Timedelta(minutes=1), freq="min").values
         for t, k in zip(ends, gap[ends])])) if len(ends) else pd.DatetimeIndex([])
    of = of.reindex(of.index.union(fill))
    is_filled = of["volume"].isna()
    of["close"] = of["close"].ffill()
    for col in ["open", "high", "low"]:
        of[col] = of[col].fillna(of["close"])
    of["volume"] = of["volume"].fillna(0)
    of["instrument_id"] = of["instrument_id"].ffill()
    idx = of.index
    # 换月按比例向前复权
    inst = of["instrument_id"]
    factor = pd.Series(1.0, index=idx)
    for i in np.where(inst.ne(inst.shift()) & inst.shift().notna())[0]:
        factor.iloc[i:] *= of["close"].iloc[i - 1] / of["close"].iloc[i]
    o, h, l, c = (of[k] * factor for k in ["open", "high", "low", "close"])
    F = pd.DataFrame(index=idx)
    atr_adj = _atr(h, l, c, ATR_N)
    floor_adj = TICK * factor
    atr_f = np.maximum(atr_adj, floor_adj)
    atr5, atr60 = np.maximum(_atr(h, l, c, 5), floor_adj), np.maximum(_atr(h, l, c, 60), floor_adj)
    for s, k in [(o, "open"), (h, "high"), (l, "low"), (c, "close")]:
        F[f"d_{k}"] = (s - c.shift(1)) / atr_f
    for n in [15, 60, 240]:
        F[f"ma_dist_{n}"] = (c - c.rolling(n).mean()) / atr_f
    for n in [15, 60]:
        F[f"er_{n}"] = _safe_div((c - c.shift(n)).abs(), c.diff().abs().rolling(n).sum(), 0)
    for k in [5, 15, 60]:
        F[f"ret_{k}"] = (c - c.shift(k)) / atr_f
    d = c.diff()
    wilder = lambda x: x.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    gain, loss = wilder(d.clip(lower=0)), wilder((-d).clip(lower=0))
    F["rsi_14"] = _safe_div(100 * gain, gain + loss, 50)
    F["atr_rel"] = atr_adj / c
    F["vol_ratio_5_60"] = atr5 / atr60
    et = _to(idx, "America/New_York")
    ldn = _to(idx, "Europe/London")
    mod_et = pd.Series(et.hour * 60 + et.minute, index=idx)
    F["tod_sin"] = np.sin(2 * np.pi * mod_et / 1440)
    F["tod_cos"] = np.cos(2 * np.pi * mod_et / 1440)
    dow = pd.Series(_trade_date(idx), index=idx).dt.dayofweek
    for i, nm in enumerate(["mon", "tue", "wed", "thu", "fri"]):
        F[f"dow_{nm}"] = (dow == i).astype(int)
    ldn_m = ldn.hour * 60 + ldn.minute
    ny_on = (mod_et >= 8 * 60) & (mod_et < 17 * 60)
    ldn_on = pd.Series((ldn_m >= 8 * 60) & (ldn_m < 16 * 60 + 30), index=idx)
    F["sess_london"] = (ldn_on & ~ny_on).astype(int)
    F["sess_ny"] = (ny_on & ~ldn_on).astype(int)
    F["sess_overlap"] = (ldn_on & ny_on).astype(int)
    F["sess_asia"] = (~ldn_on & ~ny_on).astype(int)
    vol = of["volume"].astype(float)
    F["relvol_60"] = vol / vol.shift(1).rolling(60).mean()
    import gold_dl.timeutil as tu                         # 宏观特征用项目里的同一份代码（本地时区按 UTC）
    tu.BJ = TZ
    from gold_dl.macro import macro_features
    for nm, v, _ in macro_features(idx, Path(macro_dir)):
        F[nm] = v
    F["is_filled"] = is_filled.astype("int8").to_numpy()
    F["instrument_id"] = inst
    F["raw_close"] = of["close"]
    F["raw_atr"] = atr_adj / factor
    return F


def segments(F):
    """窗口段编号：断点 = 换合约，或间隔不是 1 分钟且中间不包含美东 17 点（每日休市、周末、节假日不算断点）"""
    ts = F.index.to_series()
    gap = ts.diff()
    sched = pd.Series(False, index=F.index)
    for t in F.index[gap > pd.Timedelta(minutes=1)]:
        a = ts.shift()[t]
        mins = pd.date_range(a + pd.Timedelta(minutes=1), t - pd.Timedelta(minutes=1), freq="min")
        sched[t] = (_to(mins, "America/New_York").hour == 17).any()
    brk = ((gap != pd.Timedelta(minutes=1)) & ~sched) | F["instrument_id"].ne(F["instrument_id"].shift())
    return brk.cumsum().astype("int32")


def transform(F, params=None):
    """长尾处理 + 标准化（训练集参数），返回模型输入的 50 列（float32）"""
    tail, sc = params or load_params()
    X = F[FEATURES].astype(float).copy()
    for c in LOG_THEN_CLIP + CLIP_ONLY:
        x = np.log(X[c].clip(lower=1e-12)) if c in LOG_THEN_CLIP else X[c]
        X[c] = x.clip(tail.loc[c, "lower"], tail.loc[c, "upper"])
    cont = [c for c in FEATURES if c not in KEEP_AS_IS]
    X[cont] = (X[cont] - sc.loc[cont, "train_mean"]) / sc.loc[cont, "train_std"]
    return X.astype("float32")


def build(bars, macro_dir=BUILD / "macro", params=None):
    F = raw_features(bars, macro_dir)
    X = transform(F, params)
    X["seg_id"] = segments(F)
    X["is_filled"] = F["is_filled"]
    X["raw_close"] = F["raw_close"]
    X["raw_atr"] = F["raw_atr"]
    return X


def last_window(X, L=60):
    """最后 L 分钟的输入窗口（L × 50）；窗口必须在同一段里、没有空值，否则返回 None 和原因"""
    if len(X) < L:
        return None, f"只有 {len(X)} 分钟，不够 {L} 分钟"
    w = X.iloc[-L:]
    if w["seg_id"].nunique() != 1:
        return None, "回看窗口里有断点（换月或长时间缺数据）"
    v = w[FEATURES].to_numpy(np.float32)
    if not np.isfinite(v).all():
        bad = [FEATURES[j] for j in np.where(~np.isfinite(v).all(0))[0]]
        return None, f"特征还有空值（预热不够）：{bad[:5]}"
    return v, ""
