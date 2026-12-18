# 宏观特征（只在 config.yaml 的 paths 里设了 macro 时才加，见 build_features.py）
# 数据：FRED 下载的 CSV，放在 paths.macro 文件夹
#   DGS2 / DGS5 / DGS10：2 / 5 / 10 年国债收益率（%，每日）；GVZCLS：黄金波动率指数（每日）
#   CPIAUCSL_first_release.csv：总 CPI 每一期的首次公布值和公布日期；GFDEGDQ188S_first_release.csv：国债占 GDP（%，季度）同上
# 不用到未来信息：
#   每日数据：日期 d 的收盘值，从美东时间 d 的下一天 00:00 起才用（即"前一个交易日的收盘值"）
#   CPI：第 m 个月的值，从 max(第 m+1 个月 20 日, 实际公布日) 起才用；用首次公布值，不用事后修订值
#     2025-10 的 CPI 因政府停摆没有公布，在 2025-11 的值可用之前沿用 2025-09 的同比
#   国债占 GDP：季度值，从 max(季度结束后 3 个月, 实际公布日的下一天) 起才用；用首次公布值
# 实际利率 = 国债收益率 − 当时已公布的最新一期总 CPI 同比（%），在每日数据上计算（日期 d 用 d 当天结束时已公布的 CPI）
# 每个序列：水平、1 天变化、5 天变化（按 FRED 的交易日，节假日空值先去掉）；国债占 GDP：水平、比上一季度的变化
import numpy as np
import pandas as pd
from gold_dl.timeutil import bj_to_et

G = "宏观"


def _daily(d, s):
    x = pd.read_csv(d / f"{s}.csv", parse_dates=["date"], na_values=".").dropna().set_index("date")[s]
    return x.astype(float)


def _first_release(d, s):
    x = pd.read_csv(d / f"{s}_first_release.csv", parse_dates=["date", "release_date"], na_values=".")
    return x.dropna(subset=[s])


def _asof(et_naive, avail, values):
    """每一分钟取 avail（美东时间，不带时区）<= 该分钟的最后一个值"""
    order = np.argsort(avail.values, kind="stable")
    a, v = avail.values[order], np.asarray(values)[order]
    i = np.searchsorted(a, et_naive.values, side="right") - 1
    out = np.where(i >= 0, v[np.maximum(i, 0)], np.nan)
    return out


def macro_features(idx, d):
    """idx：不带时区的北京时间分钟；d：宏观数据文件夹。返回 [(列名, 数值, 说明), ...]"""
    et = pd.Series(bj_to_et(idx).tz_localize(None), index=idx)
    res = []

    # CPI 同比（%），以及每一期从什么时候起可用
    cpi = _first_release(d, "CPIAUCSL").set_index("date")
    yoy = (cpi["CPIAUCSL"] / cpi["CPIAUCSL"].shift(12, freq="MS").reindex(cpi.index) - 1) * 100
    fixed = cpi.index + pd.offsets.MonthBegin(1) + pd.Timedelta(days=19)
    cpi_avail = pd.Series(np.maximum(fixed.values, cpi["release_date"].values), index=cpi.index)[yoy.notna()]
    yoy = yoy.dropna()

    def daily_block(x, name, desc):
        avail = pd.Series(x.index + pd.Timedelta(days=1))
        for suf, v, txt in [("", x, "水平"), ("_d1", x.diff(1), "比前 1 个交易日的变化"),
                            ("_d5", x.diff(5), "比前 5 个交易日的变化")]:
            res.append((f"{name}{suf}", _asof(et, avail, v.values), f"{desc}，{txt}；前一个交易日的值"))

    for k in [2, 5, 10]:
        y = _daily(d, f"DGS{k}")
        daily_block(y, f"m_dgs{k}", f"{k} 年国债收益率（%）")
        # 日期 d 当天结束时（美东 d+1 00:00 前）已公布的最新 CPI 同比
        cpi_at = _asof(pd.Series(y.index + pd.Timedelta(hours=23, minutes=59)), cpi_avail.reset_index(drop=True), yoy.values)
        real = (y - cpi_at).dropna()
        daily_block(real, f"m_real{k}", f"{k} 年实际利率 = {k} 年国债收益率 − 总 CPI 同比（%，CPI 用当时已公布的最新一期）")

    daily_block(_daily(d, "GVZCLS"), "m_gvz", "黄金波动率指数 GVZ")

    debt = _first_release(d, "GFDEGDQ188S").set_index("date")
    fixed = debt.index + pd.offsets.QuarterEnd(0) + pd.DateOffset(months=3)
    avail = pd.Series(np.maximum(fixed.values, (debt["release_date"] + pd.Timedelta(days=1)).values))
    lv = debt["GFDEGDQ188S"]
    res.append(("m_debt_gdp", _asof(et, avail, lv.values), "联邦债务占 GDP（%），当时已公布的最新一季（首次公布值）"))
    res.append(("m_debt_gdp_dq", _asof(et, avail, lv.diff().values), "联邦债务占 GDP 比上一季度的变化（百分点）"))
    return res
