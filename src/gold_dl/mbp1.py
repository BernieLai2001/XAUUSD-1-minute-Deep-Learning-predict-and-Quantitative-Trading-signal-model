# 读取 Databento MBP-1 原始文件（每月一个 .dbn.zst），以及有效盘口的判断
import glob
import os
import time

import databento as db
import numpy as np

from gold_dl.config import CFG, ROOT

CHUNK = 5_000_000   # 每次读入的记录数，一个月的文件约 1–2 亿条，分块读避免内存不够


def batch_dirs():
    """config.yaml 的 paths.mbp1_batch：一个下载文件夹，或按时间先后列出的几个文件夹（例如往前补下的更早数据）"""
    v = CFG["paths"]["mbp1_batch"]
    return [ROOT / d for d in ([v] if isinstance(v, str) else v)]


def files(src=None):
    """MBP-1 月度文件，按文件名里的日期排序（不按文件夹名：几个下载文件夹的名字和时间先后无关）。
    src：一个文件夹、几个文件夹的列表，或不给（= config.yaml 的 mbp1_batch）。几个文件夹的日期不能重叠"""
    dirs = batch_dirs() if src is None else ([src] if isinstance(src, (str, os.PathLike)) else list(src))
    fs = sorted((fn for d in dirs for fn in glob.glob(f"{d}/*.mbp-1.dbn.zst")), key=os.path.basename)
    span = [os.path.basename(fn).split(".")[0].split("-")[-2:] for fn in fs]   # glbx-mdp3-开始-结束
    for (_, e0), (s1, _) in zip(span, span[1:]):
        assert e0 < s1, f"MBP-1 文件日期重叠：…{e0} 之后是 {s1}…"
    return fs


def file_chunks(fn, count=CHUNK):
    """逐块读一个 MBP-1 文件，每块是一个 DataFrame（索引为 UTC 时间）"""
    return db.DBNStore.from_file(fn).to_df(count=count)


def chunks(src=None, count=CHUNK):
    """按时间顺序逐块读所有 MBP-1 文件；每读完一个文件打印记录数和累计用时"""
    t0 = time.time()
    for fn in files(src):
        n = 0
        for chunk in file_chunks(fn, count):
            n += len(chunk)
            yield chunk
        print(f"{os.path.basename(fn)}: {n:,} records, {time.time() - t0:.0f}s", flush=True)


def valid_book(bid, ask, bsz, asz):
    """有效盘口：买一、卖一价都有值，卖一 > 买一（排除竞价时的交叉盘口），两边挂单量都 > 0"""
    return np.isfinite(bid) & np.isfinite(ask) & (ask > bid) & (bsz > 0) & (asz > 0)
