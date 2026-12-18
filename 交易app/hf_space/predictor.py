# Prediction core of the public app (Hugging Face Space).
# Uses the SAME code as the M6 test-set evaluation and the live app:
#   live/features_live.py  -> the 50 model features (same definitions, tail clipping and z-scores fitted on the training set)
#   live/cbl_numpy.py      -> CNN-BiLSTM forward pass in numpy (checked against the cluster's TensorFlow output to 6e-4)
# Both files are byte-for-byte copies from the repository (see CODE_VERSION.txt and 交易app/hf_space_sync.py).
#
# Input: 1-minute bars of COMEX gold futures (GC), either fetched from Yahoo Finance (GC=F) or uploaded as a CSV.
# Output: for 6 heads (long/short x 15/30/60 minutes), probabilities that the take-profit is hit first, the stop-loss
#         is hit first, or neither within the horizon; plus flags that tell a person to check the prediction.
import os
import sys
import threading
import time
import urllib.request
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "live"))
import features_live as fl  # noqa: E402
from cbl_numpy import CBL  # noqa: E402

SEEDS = (42, 43, 44)
HEADS = [("long", 15), ("long", 30), ("long", 60), ("short", 15), ("short", 30), ("short", 60)]
# class shares of each head in the training set (TP first, SL first, timeout), shown next to the model's probabilities
BASE = np.array([[0.335, 0.473, 0.192], [0.352, 0.448, 0.200], [0.364, 0.430, 0.206],
                 [0.333, 0.475, 0.191], [0.352, 0.450, 0.198], [0.361, 0.433, 0.206]])
# flag thresholds, both fixed BEFORE any test-set use:
SEED_SD_FLAG = 0.052   # 90th percentile on val1 of the largest standard deviation across the 3 seeds' probabilities
Z_FLAG = 10.58         # 99.9th percentile on the training set of the largest |z| among continuous features at the last bar
L = 60                 # look-back window (minutes)
MIN_BARS = 300         # 240-minute moving average + 60-minute window
MAX_BYTES = 5_000_000
MAX_ROWS = 50_000
MACRO = HERE / "macro"
PARAMS = fl.load_params(HERE / "params")
MODELS = [CBL(HERE / "live" / "model" / f"seed{s}.weights.npz", HERE / "live" / "model" / f"seed{s}.keras")
          for s in SEEDS]
CONT = [i for i, f in enumerate(fl.FEATURES) if f not in fl.KEEP_AS_IS]


class InputError(Exception):
    """Bad input: the message is shown to the user as is."""


# ---------------- macro data (FRED, public, no key needed) ----------------
_last_macro = {"t": 0.0, "notes": [], "running": False}


def update_macro(max_age_s=6 * 3600):
    """Refresh the 4 daily FRED series at most every 6 hours, in a background thread (takes ~30 s), so a request
    never waits for it; files are replaced atomically, and on failure the bundled files are kept."""
    if time.time() - _last_macro["t"] >= max_age_s and not _last_macro["running"]:
        _last_macro["running"] = True
        threading.Thread(target=_refresh_macro, daemon=True).start()
    return _last_macro["notes"]


def _refresh_macro():
    notes = []
    for s in ["DGS2", "DGS5", "DGS10", "GVZCLS"]:
        try:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}&cosd=2026-01-01"
            with urllib.request.urlopen(url, timeout=60) as r:
                new = pd.read_csv(StringIO(r.read().decode()), dtype=str)
            new.columns = ["date", s]
            new[s] = new[s].replace("", ".").fillna(".")
            old = pd.read_csv(MACRO / f"{s}.csv", dtype=str)
            out = pd.concat([old[old["date"] < new["date"].min()], new]).drop_duplicates("date", keep="last")
            tmp = MACRO / f"{s}.csv.tmp"
            out.to_csv(tmp, index=False)
            os.replace(tmp, MACRO / f"{s}.csv")
        except Exception as e:  # network problems: keep the bundled file
            notes.append(f"{s}: update failed ({type(e).__name__}), using bundled data")
    _last_macro.update(t=time.time(), notes=notes, running=False)


def macro_end():
    """Last date with a value in every daily macro series."""
    ends = []
    for s in ["DGS2", "DGS5", "DGS10", "GVZCLS"]:
        d = pd.read_csv(MACRO / f"{s}.csv", na_values=".").dropna()
        ends.append(pd.Timestamp(d["date"].iloc[-1]))
    return min(ends)


# ---------------- inputs ----------------
def fetch_yahoo():
    """Last 5 days of 1-minute GC=F bars from Yahoo Finance (front-month COMEX gold, usually delayed)."""
    import yfinance as yf
    try:
        d = yf.Ticker("GC=F").history(period="5d", interval="1m", prepost=True)
    except Exception as e:
        raise InputError(f"Could not download data from Yahoo Finance ({type(e).__name__}). "
                         "Try again in a minute, or upload a CSV instead.")
    if d is None or len(d) == 0:
        raise InputError("Yahoo Finance returned no data (it may be rate-limiting this server). "
                         "Try again in a minute, or upload a CSV instead.")
    d = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    d.index = d.index.tz_convert("UTC").tz_localize(None)
    now = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("min")
    d = d[d.index < now]                      # drop the minute that is still forming
    return d


def read_csv(path):
    """Uploaded CSV -> bars. Columns: time (UTC, or with a UTC offset), open, high, low, close, volume."""
    p = Path(path)
    if p.stat().st_size > MAX_BYTES:
        raise InputError(f"The file is {p.stat().st_size / 1e6:.1f} MB; the limit is {MAX_BYTES / 1e6:.0f} MB "
                         f"(about {MAX_ROWS:,} rows). Only the last few hundred minutes are needed.")
    try:
        df = pd.read_csv(p, dtype=str, keep_default_na=False)   # keep the raw text for error messages
    except Exception as e:
        raise InputError(f"This file could not be read as a CSV ({type(e).__name__}). "
                         "Save it as comma-separated text with a header row.")
    df.columns = [str(c).strip().lower() for c in df.columns]
    tcol = next((c for c in ["time", "timestamp", "datetime", "date"] if c in df.columns), None)
    miss = [c for c in ["open", "high", "low", "close", "volume"] if c not in df.columns]
    if tcol is None or miss:
        raise InputError("Missing column(s): " + ", ".join(([] if tcol else ["time"]) + miss) +
                         ". Required header: time,open,high,low,close,volume")
    if len(df) > MAX_ROWS:
        raise InputError(f"The file has {len(df):,} rows; the limit is {MAX_ROWS:,}.")
    t = pd.to_datetime(df[tcol], utc=True, errors="coerce")
    if t.isna().any():
        i = int(np.where(t.isna())[0][0])
        raise InputError(f"Row {i + 2}: time '{df[tcol].iloc[i]}' is not a date-time "
                         "(use e.g. 2026-12-18 14:05:00, assumed UTC if no offset).")
    num = df[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce")
    if num.isna().any().any():
        r, c = np.argwhere(num.isna().to_numpy())[0]
        raise InputError(f"Row {r + 2}, column '{num.columns[c]}': '{df[num.columns[c]].iloc[r]}' is empty or not a number.")
    num.index = pd.DatetimeIndex(t).tz_localize(None)
    return num


def check_bars(b):
    """Checks shared by both inputs; returns cleaned bars sorted by time."""
    if not np.isfinite(b.to_numpy(float)).all():
        raise InputError("Some values are infinite or missing.")
    if b.index.duplicated().any():
        raise InputError(f"Duplicate time {b.index[b.index.duplicated()][0]}: each minute must appear once.")
    b = b.sort_index()
    if (b.index.second != 0).any():
        raise InputError("Times must be whole minutes (bar start times of 1-minute bars).")
    step = b.index.to_series().diff().dropna()
    if len(step) and step.median() != pd.Timedelta(minutes=1):
        raise InputError(f"Bars must be 1 minute apart; the typical gap here is {step.median()}.")
    px = b[["open", "high", "low", "close"]]
    if (px <= 0).any().any() or (b["volume"] < 0).any():
        raise InputError("Prices must be positive and volume must not be negative.")
    if not px.stack().between(500, 20_000).all():
        raise InputError("Prices must be COMEX gold futures in USD per troy ounce (expected 500 to 20,000).")
    bad = (b["high"] < px.max(axis=1) - 1e-9) | (b["low"] > px.min(axis=1) + 1e-9)
    if bad.any():
        raise InputError(f"At {bad.idxmax()}: high must be the largest and low the smallest of open/high/low/close.")
    if b.index[-1] > pd.Timestamp.now(tz="UTC").tz_localize(None) + pd.Timedelta(minutes=2):
        raise InputError(f"The last bar ({b.index[-1]} UTC) is in the future. Times must be in UTC.")
    if b.index[0] < pd.Timestamp("2021-01-15"):
        raise InputError("Bars before 2021-01-15 are not supported (no macro data bundled for them).")
    if (b["volume"] > 0).sum() < MIN_BARS:
        raise InputError(f"Only {(b['volume'] > 0).sum()} bars with trading volume; at least {MIN_BARS} "
                         "consecutive minutes are needed (240-minute average + 60-minute window).")
    return b


# ---------------- prediction ----------------
def predict(bars):
    """bars: DataFrame (UTC minute index, open, high, low, close, volume). Returns a dict for the UI."""
    t0 = time.perf_counter()
    bars = check_bars(bars)
    bars = bars.assign(instrument_id=1)       # one continuous contract (a roll shows up as a price jump)
    X = fl.build(bars, MACRO, PARAMS)
    t1 = time.perf_counter()
    win, why = fl.last_window(X, L)
    if win is None:
        raise InputError("The last 60 minutes cannot be used: " + why.replace("只有", "only ").replace(
            "分钟，不够", " minutes, fewer than ").replace("回看窗口里有断点（换月或长时间缺数据）",
            "there is a break in the last 60 minutes (a gap longer than 30 minutes or a market halt)").replace(
            "特征还有空值（预热不够）", "some features are still empty (not enough history)"))
    P = np.stack([m.probs(win)[0] for m in MODELS])                       # (3 seeds, 6 heads, 3 classes)
    t2 = time.perf_counter()
    p, sd = P.mean(0), P.std(0)
    last = X.iloc[-1]
    t_last = X.index[-1]
    flags = []
    if sd.max() > SEED_SD_FLAG:
        flags.append(f"The 3 trained copies of the model disagree (largest spread {sd.max():.3f} > {SEED_SD_FLAG}, "
                     "the level exceeded by only 10% of validation predictions).")
    zmax = float(np.abs(win[-1, CONT]).max())
    if zmax > Z_FLAG:
        f = fl.FEATURES[CONT[int(np.abs(win[-1, CONT]).argmax())]]
        flags.append(f"Unusual market conditions: feature '{f}' is {zmax:.1f} standard deviations from its "
                     f"training mean (beyond 99.9% of training minutes).")
    nfill = int(X["is_filled"].iloc[-L:].sum())
    if nfill > 5:
        flags.append(f"{nfill} of the last 60 minutes had no trades and were filled with the previous price.")
    lag = (pd.Timestamp.now(tz="UTC").tz_localize(None) - t_last).total_seconds() / 60
    if lag > 30:
        flags.append(f"The last bar is {lag / 60:.1f} hours old (market closed or delayed data): "
                     "this is a prediction for that past minute, not for now.")
    mend = macro_end()
    if t_last.normalize() - mend > pd.Timedelta(days=7):
        flags.append(f"Macro data (Treasury yields, gold volatility index) end on {mend.date()}, more than "
                     "7 days before the last bar.")
    atr = float(X["raw_atr"].iloc[-1])
    close = float(X["raw_close"].iloc[-1])
    rows = []
    for j, (side, h) in enumerate(HEADS):
        dist = 2 * atr * np.sqrt(h / 15)                                 # SL = 2 x ATR x sqrt(H/15), TP at the same distance
        sgn = 1 if side == "long" else -1
        rows.append({"side": side, "h": h, "tp": p[j, 0], "sl": p[j, 1], "to": p[j, 2],
                     "base_tp": BASE[j, 0], "base_sl": BASE[j, 1], "sd": sd[j].max(),
                     "tp_px": close + sgn * dist, "sl_px": close - sgn * dist})
    return {"t_last": t_last, "close": close, "atr": atr, "rows": rows, "flags": flags,
            "closes": X["raw_close"].iloc[-240:], "n_bars": len(bars),
            "sec_features": t1 - t0, "sec_model": t2 - t1, "sec_total": t2 - t0}
