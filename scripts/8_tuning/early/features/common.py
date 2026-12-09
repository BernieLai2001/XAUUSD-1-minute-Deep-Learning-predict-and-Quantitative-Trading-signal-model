# 特征测试共用的东西（2026-12-04，用户要求"特征方面，每次去掉一组和加 7 个长历史特征，没测的全部都测"）
#   7 组特征照抄 scripts/7_models/overfit_diagnosis.py 的测试 7（按 M3 的特征分类，共 33 个）
#   7 个长历史特征：build_long.py 算的 long.npz；用训练样本的均值和标准差标准化，空值（数据开头不够 5 天的）填 0，
#     和 12-01 LightGBM 那次（whypoor/step8_lgbm_long.py）完全相同
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GROUPS = {"price_change": ["d_open", "d_high", "d_low", "d_close"],
          "trend": ["ma_dist_15", "ma_dist_60", "ma_dist_240", "er_15", "er_60"],
          "momentum": ["ret_5", "ret_15", "ret_60", "rsi_14"],
          "volatility": ["atr_rel", "vol_ratio_5_60"],
          "order_flow": ["delta_ratio_1", "delta_ratio_5", "delta_ratio_15", "book_imb", "ofi_depth_adj"],
          "liquidity": ["spread_atr", "relvol_60"],
          "time": ["tod_sin", "tod_cos", "dow_mon", "dow_tue", "dow_wed", "dow_thu", "dow_fri",
                   "sess_london", "sess_ny", "sess_overlap", "sess_asia"]}
GROUP_ZH = {"price_change": "价格变化", "trend": "趋势与趋势强度", "momentum": "动量", "volatility": "波动率",
            "order_flow": "订单流", "liquidity": "流动性", "time": "时间"}
VARIANTS = [f"drop_{g}" for g in GROUPS] + ["long7"]
LAGS7 = [0, 1, 2, 5, 15, 30, 59]


def long_feats(arr):
    L = np.load(HERE / "long.npz")
    F = L["F"].astype(np.float64)
    assert len(F) == len(arr["X_all"])
    tr = arr["end_train"]
    mu, sd = np.nanmean(F[tr], 0), np.nanstd(F[tr], 0)
    return np.nan_to_num((F - mu) / sd).astype(np.float32)


def keep_cols(arr, g):
    names = list(arr["feature_names"])
    assert len(names) == 33 and all(c in names for c in GROUPS[g])
    return [i for i, n in enumerate(names) if n not in GROUPS[g]]


def variant_X(arr, var):
    """返回（这个设置用的 X_all，长历史特征有几列）；full = 现在的设置（全部 33 个特征）"""
    X = arr["X_all"]
    assert X.dtype == np.float32
    if var == "full":
        return X, 0
    if var == "long7":
        return np.ascontiguousarray(np.hstack([X, long_feats(arr)])), 7
    assert var.startswith("drop_")
    return np.ascontiguousarray(X[:, keep_cols(arr, var[5:])]), 0
