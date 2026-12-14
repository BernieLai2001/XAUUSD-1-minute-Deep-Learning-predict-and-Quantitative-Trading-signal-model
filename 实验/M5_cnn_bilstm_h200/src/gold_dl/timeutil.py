# 时区转换。项目里所有处理后的时间都是"本地时间"、不带时区；本地时区 = config.yaml 的 data.time_zone
#   不设时 = 北京时间 Asia/Shanghai（原项目）；4 年新数据（CNN-BiLSTM）设为 UTC
#   本地时区必须没有夏令时（固定时差），否则一分钟可能重复或缺失
# 函数名里的 bj 是历史名字，指"本地时间"
import pandas as pd
from gold_dl.config import CFG

BJ = CFG["data"].get("time_zone", "Asia/Shanghai")
_off = {pd.Timestamp(f"2025-{m:02d}-15", tz=BJ).utcoffset() for m in (1, 7)}
assert len(_off) == 1, f"data.time_zone = {BJ} 有夏令时，不能作为本地时区"
LOCAL_OFFSET_NS = int(_off.pop().total_seconds()) * 1_000_000_000   # 本地时间 − UTC（纳秒）；北京 = 8 小时，UTC = 0
ET = "America/New_York"
CT = "America/Chicago"


def utc_to_bj(idx):
    """Databento 的 UTC 时间 → 不带时区的本地时间"""
    return idx.tz_convert(BJ).tz_localize(None)


def bj_to(idx, tz):
    """不带时区的本地时间 → 指定时区（带时区）"""
    return idx.tz_localize(BJ).tz_convert(tz)


def bj_to_et(idx):
    """不带时区的本地时间 → 美东时间（带时区，自动处理夏令时）"""
    return bj_to(idx, ET)


def split_time(cfg_split, key):
    """config.yaml split 下的分界时刻 → 程序内部用的不带时区本地时间。
    split.tz（可不设）= 分界时刻写的是哪个时区；不设时按本地时间读，和原来相同"""
    t = pd.Timestamp(cfg_split[key])
    tz = cfg_split.get("tz")
    return t if tz is None else t.tz_localize(tz).tz_convert(BJ).tz_localize(None)


def trade_date(idx):
    """CME 交易日：芝加哥时间 17:00 开盘算下一个交易日，即芝加哥时间 + 7 小时后取日期（不带时区）"""
    return (bj_to(idx, CT) + pd.Timedelta(hours=7)).tz_localize(None).normalize()
