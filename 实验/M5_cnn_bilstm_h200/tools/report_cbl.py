# CNN-BiLSTM 调参结果汇总（H200 上的 111 次；只用训练集和 val1）
#   规则 2（主要指标）：比默认（s0）的均值高 0.0010 以上，并且 3 个种子都高于这个均值 = 更好；低 0.0010 以上 = 更差；其余 = 差不多
#   规则 1（方向）：方向 AUC 按 val1 交易日有放回重抽样 200 次（随机种子 0）的 95% 区间下限 > 0.5 = 能预测方向
#   方向 AUC：6 个头里碰到止盈或止损的样本，用 p(止盈)/(p(止盈)+p(止损)) 排序算 AUC，6 个头平均（和以前的报告相同）
#   用的 logits = 早停（连续 10 个 epoch 没有新低）选中的那一步；先用 logits 重算主要指标，核对和训练时记录的一致
#   用法：python tools/report_cbl.py [结果文件夹，默认 results_h200]  → <结果文件夹>/summary.json
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
os.environ.setdefault("GOLD_DL_ROOT", str(HERE))
from gold_dl import experiment as ex  # noqa: E402
from gold_dl.evaluation import naive_probs  # noqa: E402
from gold_dl.timeutil import BJ, trade_date  # noqa: E402

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results_h200"
B, SEEDS = 200, (42, 43, 44)
arr = np.load(HERE / "data" / "arrays_train_val1.npz", allow_pickle=False)
assert str(arr["time_zone"]) == BJ == "UTC", (str(arr["time_zone"]), BJ)
y1, pn = arr["y_val1"], naive_probs(arr["y_train"])
days = np.asarray(trade_date(pd.DatetimeIndex(pd.to_datetime(arr["time_ns"][arr["end_val1"]]))))
ud, dix = np.unique(days, return_inverse=True)
rng = np.random.default_rng(0)
W = np.stack([np.bincount(rng.integers(0, len(ud), len(ud)), minlength=len(ud))[dix] for _ in range(B)]).astype(np.float64)
print(f"val1：{len(y1):,} 个样本，{len(ud)} 个交易日（{pd.Timestamp(ud[0]).date()} → {pd.Timestamp(ud[-1]).date()}）", flush=True)


def sm(l):
    z = l - l.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def dir_auc_w(p, Wm):
    """方向 AUC（同分算一半），Wm 的每一行是一组样本权重；返回每一行的 AUC（6 个头平均）"""
    out = []
    for j in range(6):
        hit = (y1[:, j] == 0) | (y1[:, j] == 1)
        sc = p[hit, j, 0] / (p[hit, j, 0] + p[hit, j, 1])
        o = np.argsort(sc, kind="mergesort")
        s, pos, w = sc[o], (y1[hit, j] == 0)[o], Wm[:, hit][:, o]
        start = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        wp, wn = np.add.reduceat(w * pos, start, axis=1), np.add.reduceat(w * ~pos, start, axis=1)
        out.append((wp * (np.cumsum(wn, axis=1) - 0.5 * wn)).sum(1) / (wp.sum(1) * wn.sum(1)))
    return np.mean(out, axis=0)


ONE = np.ones((1, len(y1)))
rows = []
for d in sorted(RES.glob("runs/*_*")):
    step, var = d.name.split("_", 1)
    recs, prim, est, bs = [], [], [], []
    for s in SEEDS:
        r = json.load(open(d / f"seed{s}.json"))
        sel = r["select"]["10"]
        lg = np.load(d / f"seed{s}.npz")[f"step{sel['best_step']}"].astype(np.float64)
        v = float(ex.primary(lg, y1, pn))
        assert abs(v - sel["val1_primary"]) < 2e-4, (d.name, s, v, sel["val1_primary"])
        p = sm(lg)
        recs.append(r)
        prim.append(v)
        est.append(dir_auc_w(p, ONE)[0])
        bs.append(dir_auc_w(p, W))
    b = np.mean(bs, axis=0)
    lo, hi = np.percentile(b, [2.5, 97.5])
    spe = recs[0]["steps_per_epoch"]
    rows.append({"step": step, "var": var, "seeds": prim, "mean": float(np.mean(prim)), "sd": float(np.std(prim, ddof=1)),
                 "dir_auc": float(np.mean(est)), "dir_lo": float(lo), "dir_hi": float(hi), "rule1": bool(lo > 0.5),
                 "params": recs[0]["params"], "best_epoch": [r["select"]["10"]["best_step"] / spe for r in recs],
                 "ran_epoch": [r["ran_steps"] / spe for r in recs], "minutes": [r["seconds"] / 60 for r in recs],
                 "hit_cap": [r["select"]["10"]["stop_step"] is None for r in recs]})
    print(f"{d.name:24s} {np.mean(prim):.4f} 方向 AUC {np.mean(est):.4f}（{lo:.4f}–{hi:.4f}）", flush=True)

base = next(r for r in rows if r["step"] == "s0")["mean"]
for r in rows:
    dl = r["mean"] - base
    r["delta"] = dl
    r["rule2"] = "默认" if r["step"] == "s0" else ("更好" if dl > 0.0010 and min(r["seeds"]) > base else ("更差" if dl < -0.0010 else "差不多"))
json.dump({"base_mean": base, "B": B, "n_days": int(len(ud)), "rows": rows}, open(RES / "summary.json", "w"), ensure_ascii=False, indent=1)
print("默认均值", round(base, 4))
