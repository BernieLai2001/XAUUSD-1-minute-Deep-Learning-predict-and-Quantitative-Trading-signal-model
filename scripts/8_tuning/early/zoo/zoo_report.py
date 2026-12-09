# 汇总基础深度模型对比（只用 val1）。两条判断规则是事先定好的（2026-12-03 用户同意）：
#   规则 1（方向）：方向 AUC 按交易日重抽样的 95% 区间整个高于 0.5，才算"能预测方向"
#   规则 2（主要指标）：比单层 LSTM + L2 1e-3 的均值高 0.0010 以上，并且 3 个种子都高于这个均值，才算"比现有深度基准好"
# 方向 AUC 的区间和 M5规划.docx 表 1 用同一个方法（dir_boot.py）：19 个交易日有放回地抽，重复 200 次，随机种子 0
# 对照：单层 LSTM + L2、Conv1D + L2（正则化测试），LightGBM（M4 最终参数）
from pathlib import Path as _Path  # 仓库里的相对位置（调参时这里写的是本机临时文件夹的绝对路径）
_TUNE = _Path(__file__).resolve().parents[2]   # scripts/8_tuning
_ROOT = _TUNE.parents[1]   # 项目根目录
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(_ROOT / "src"))
from gold_dl import experiment as ex
from gold_dl.evaluation import naive_probs
from gold_dl.timeutil import trade_date

HERE = Path(__file__).resolve().parent
B = int(sys.argv[1]) if len(sys.argv) > 1 else 200
arr, _ = ex.load()
y1 = arr["y_val1"]
p_naive = naive_probs(arr["y_train"])
days = np.asarray(trade_date(pd.DatetimeIndex(pd.to_datetime(arr["time_ns"][arr["end_val1"]]))))
ud, dix = np.unique(days, return_inverse=True)
rng = np.random.default_rng(0)
W = np.stack([np.bincount(rng.integers(0, len(ud), len(ud)), minlength=len(ud))[dix] for _ in range(B)])


def sm(l):
    z = l - l.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)


def dir_auc(p, w=None):
    out = []
    for j in range(6):
        hit = (y1[:, j] == 0) | (y1[:, j] == 1)
        sc = p[hit, j, 0] / (p[hit, j, 0] + p[hit, j, 1])
        out.append(roc_auc_score(y1[hit, j] == 0, sc, sample_weight=None if w is None else w[hit]))
    return float(np.mean(out))


def size_auc(p):
    out = []
    for j in range(6):
        lab = y1[:, j] >= 0
        out.append(roc_auc_score(y1[lab, j] != 2, 1 - p[lab, j, 2]))
    return float(np.mean(out))


def load_sets():
    sets = {}
    for m, label in (("mlp", "浅层神经网络（231 个数）"), ("gru", "GRU"), ("bilstm", "双向 LSTM"), ("tcn", "TCN"), ("transformer", "小型 Transformer")):
        fs = sorted(glob.glob(str(HERE / "runs" / m / "seed*.json")))
        if fs:
            recs = [json.load(open(f)) for f in fs]
            sets[label] = {"logits": [np.load(f.replace(".json", ".npy")).astype(np.float64) for f in fs], "recs": recs}
    R = str(_ROOT / "results/regularization/runs/")
    for m, label in (("lstm", "对照：单层 LSTM + L2"), ("conv1d", "对照：Conv1D + L2")):
        fs = [f"{R}{m}/l20.001_seed{s}.json" for s in (42, 43, 44)]
        sets[label] = {"logits": [np.load(f.replace(".json", ".npy")).astype(np.float64) for f in fs],
                       "recs": [json.load(open(f)) for f in fs]}
    lg = []
    for f in sorted(glob.glob(str(_ROOT / "results/m4/lgbm/seed*/predictions.npz"))):
        p = np.load(f); h1 = p["half1"]
        assert np.array_equal(p["y"][h1], y1)
        lg.append(p["logits"][h1].astype(np.float64))
    sets["对照：LightGBM（M4）"] = {"logits": lg, "recs": None}
    return sets


sets = load_sets()
base = [r["val1_primary"] for r in sets["对照：单层 LSTM + L2"]["recs"]]
base_mean = float(np.mean(base))
rows = []
for name, s in sets.items():
    ps = [sm(l) for l in s["logits"]]
    prim = [float(ex.primary(l, y1, p_naive)) for l in s["logits"]]
    if s["recs"]:                                   # 核对：用存下来的 logits 重算，应该和训练时记录的一样
        assert np.allclose(prim, [r["val1_primary"] for r in s["recs"]], atol=2e-4), (name, prim)
    est = float(np.mean([dir_auc(p) for p in ps]))
    bs = np.array([np.mean([dir_auc(p, W[b]) for p in ps]) for b in range(B)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    v = np.array(prim); dlt = v.mean() - base_mean
    rule2 = "—" if name.startswith("对照") else ("比现有深度基准好" if dlt > 0.0010 and (v > base_mean).all()
                                                else ("比现有深度基准差" if dlt < -0.0010 else "差不多（±0.0010 以内）"))
    rows.append({"model": name, "n_seeds": len(prim), "primary_seeds": [round(x, 4) for x in prim],
                 "primary_mean": float(v.mean()), "primary_sd": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
                 "delta_vs_lstm_l2": float(dlt), "rule2": rule2,
                 "dir_auc": est, "dir_lo": float(lo), "dir_hi": float(hi), "rule1": "能预测方向" if lo > 0.5 else "区间包含 0.5（和瞎猜分不开）",
                 "size_auc": float(np.mean([size_auc(p) for p in ps])),
                 "params": s["recs"][0]["params"] if s["recs"] else None,
                 "best_step_mean": float(np.mean([r["best_step"] for r in s["recs"]])) if s["recs"] else None,
                 "seconds_mean": float(np.mean([r["seconds"] for r in s["recs"]])) if s["recs"] else None})
    r = rows[-1]
    print(f"{name:24s} 种子 {r['n_seeds']} | 主要指标 {r['primary_mean']:.4f} ± {r['primary_sd']:.4f} {r['primary_seeds']} | 比 LSTM+L2 {dlt:+.4f} → {rule2} | "
          f"方向 AUC {est:.3f}（{lo:.3f}–{hi:.3f}）→ {r['rule1']} | 幅度 AUC {r['size_auc']:.3f} | 参数 {r['params']} | "
          f"最好一步 {r['best_step_mean']} | 每次 {r['seconds_mean'] and round(r['seconds_mean'])} 秒", flush=True)
print(f"单层 LSTM + L2 的均值（规则 2 的基准）：{base_mean:.4f}")
json.dump({"base_mean_lstm_l2": base_mean, "B": B, "rows": rows}, open(HERE / f"summary_B{B}.json", "w"), ensure_ascii=False, indent=1)
