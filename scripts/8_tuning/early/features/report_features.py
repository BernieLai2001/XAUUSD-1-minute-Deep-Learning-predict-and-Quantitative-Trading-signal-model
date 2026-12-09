# 汇总特征测试（2026-12-04；只用 val1，不碰 val2 和测试集 B；不改项目文件）
#   每个模型只和它自己"现在的设置"（全部 33 个特征）比；其他设置都不变
#   两条判断规则和 lookback/report.py、zoo_report.py 相同（2026-12-03 用户同意）：
#     规则 2（主要指标）：均值比现在的设置高 0.0010 以上，并且每个种子都高于现在设置的均值 → 更好；
#                         均值低 0.0010 以上 → 更差；其他 → 差不多
#     规则 1（方向）：方向 AUC 按交易日重抽样的 95% 区间整个高于 0.5 → 能预测方向
#                     （19 个交易日有放回地抽 200 次，随机种子 0；每次抽样里先把种子平均）
#   用法：python report_features.py → summary.json（表用 table_features.py，图用 plot_features.py）
from pathlib import Path as _Path  # 仓库里的相对位置（调参时这里写的是本机临时文件夹的绝对路径）
_TUNE = _Path(__file__).resolve().parents[2]   # scripts/8_tuning
_ROOT = _TUNE.parents[1]   # 项目根目录
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ZOO, LBK = HERE.parent / "zoo", HERE.parent / "lookback"
src = open(ZOO / "zoo_report.py").read().split("def load_sets")[0]   # 复用 zoo_report.py 的数据、权重 W（B = 200，种子 0）和 dir_auc
g = {"__file__": str(ZOO / "zoo_report.py")}
sys.argv = ["x", "200"]
exec(src, g)
ex, y1, W, sm, dir_auc, pn = g["ex"], g["y1"], g["W"], g["sm"], g["dir_auc"], g["p_naive"]
sys.path.insert(0, str(HERE))
import common as C

PROJ = Path(str(_ROOT))
REG = PROJ / "results/regularization/runs"
S3 = (42, 43, 44)


def new(tag, ss=S3):
    return [HERE / "runs" / tag / f"seed{s}" for s in ss]


def lbk(tag, ss=S3):
    return [LBK / "runs" / tag / f"seed{s}" for s in ss]


def zoo(m):
    return [ZOO / "runs" / m / f"seed{s}" for s in S3]


def reg(m):
    return [REG / m / f"l20.001_seed{s}" for s in S3]


# 每一行：（设置，表格里的写法，图上的短写法）
VARS = [("full", "现在的设置（全部 33 个特征）", "全部 33 个（现在）")]
for gname, cols in C.GROUPS.items():
    VARS.append((f"drop_{gname}", f"去掉{C.GROUP_ZH[gname]}（{len(cols)} 个，剩 {33 - len(cols)} 个）", f"去掉{C.GROUP_ZH[gname]}"))
VARS.append(("long7", "加 7 个长历史特征（共 40 个）", "加 7 个长历史特征"))
# （模型，现在的设置的结果，其他设置的结果）
GROUPS = [
    ("逻辑回归（L1、C = 0.01）", lbk("logregL1_l7", (0,)), lambda v: new(f"logregL1_{v}", (0,))),
    ("LightGBM", lbk("lgbm_l7"), lambda v: new(f"lgbm_{v}")),
    ("Conv1D", reg("conv1d"), lambda v: new(f"conv1d_{v}")),
    ("单层 LSTM", reg("lstm"), lambda v: new(f"lstm_{v}")),
    ("浅层神经网络（4.8）", zoo("mlp"), lambda v: new(f"mlp_{v}")),
    ("双向 LSTM", zoo("bilstm"), lambda v: new(f"bilstm_{v}")),
    ("小型 Transformer", zoo("transformer"), lambda v: new(f"transformer_{v}")),
]


def load(stems):
    out = []
    for s in stems:
        j, n = Path(f"{s}.json"), Path(f"{s}.npy")      # 不用 with_suffix：文件名 l20.001_seed42 里有点号
        if not j.exists():
            return None
        out.append((json.load(open(j)), np.load(n).astype(np.float64)))
    return out


def dir_auc_fast(p, Wm):
    """和 dir_auc 相同的方向 AUC（6 个头平均；同分算一半），一次算完 Wm 的每一行权重（每行 = 一次按交易日重抽样）。
    AUC = Σ 涨的权重 ×（分数比它低的跌的权重 + 同分的一半）/（涨的总权重 × 跌的总权重）"""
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


def prim(d):
    v = np.array([float(ex.primary(l, y1, pn)) for _, l in d])
    assert np.allclose(v, [r["val1_primary"] for r, _ in d], atol=2e-4), v   # 用存下来的 logits 重算，应和训练时记录的一样
    return v


rows, missing = [], []
for model, base_stems, var_stems in GROUPS:
    base = load(base_stems)
    if base is None:
        missing.append(f"{model}：现在的设置（基准）")
        continue
    base_mean = float(prim(base).mean())
    for var, lab, short in VARS:
        d = base if var == "full" else load(var_stems(var))
        if d is None:
            missing.append(f"{model}：{short}")
            continue
        v = prim(d)
        ps = [sm(l) for _, l in d]
        est = float(np.mean([dir_auc(p) for p in ps]))
        bs = np.mean([dir_auc_fast(p, W) for p in ps], axis=0)
        for b in (0, 1, 2):                        # 快算法和 zoo_report.py 的 dir_auc（sklearn）逐个核对
            assert abs(bs[b] - np.mean([dir_auc(p, W[b]) for p in ps])) < 1e-10
        assert abs(est - np.mean([dir_auc_fast(p, np.ones((1, W.shape[1])))[0] for p in ps])) < 1e-10
        lo, hi = np.percentile(bs, [2.5, 97.5])
        dlt = float(v.mean() - base_mean)
        if var == "full":
            r2 = "现在的设置"
        elif dlt > 0.0010 and (v > base_mean).all():
            r2 = "更好"
        elif dlt < -0.0010:
            r2 = "更差"
        else:
            r2 = "差不多"
        rows.append({"model": model, "var": var, "label": lab, "short": short, "is_base": var == "full",
                     "n": len(v), "seeds": v.tolist(), "mean": float(v.mean()),
                     "sd": float(v.std(ddof=1)) if len(v) > 1 else None, "base_mean": base_mean, "delta": dlt,
                     "delta_seeds": (v - base_mean).tolist(), "rule2": r2,
                     "dir_auc": est, "dir_lo": float(lo), "dir_hi": float(hi),
                     "rule1": "能预测方向" if lo > 0.5 else "和瞎猜分不开",
                     "params": d[0][0].get("params"), "best_step": [r.get("best_step") for r, _ in d],
                     "steps": [r.get("steps") for r, _ in d], "converged": d[0][0].get("converged")})
        r = rows[-1]
        sd = f" ± {r['sd']:.4f}" if r["sd"] is not None else "（1 次）"
        print(f"{model:24s} {short:14s} 主要指标 {r['mean']:.4f}{sd} [{' '.join(f'{x:.4f}' for x in v)}] "
              f"比基准 {dlt:+.4f} → {r2} | 方向 AUC {est:.3f}（{lo:.3f}–{hi:.3f}）→ {r['rule1']} | "
              f"参数 {r['params']} | 最好一步 {r['best_step']} / {r['steps']}", flush=True)

# 核对：本次脚本用全部 33 个特征重跑，应和已有结果一样
checks = {}
for name, mine, old in (("Conv1D", new("conv1d_full"), reg("conv1d")), ("浅层神经网络", new("mlp_full"), zoo("mlp")),
                        ("逻辑回归 L1", new("logregL1_full", (0,)), lbk("logregL1_l7", (0,)))):
    a, b = load(mine), load(old)
    if a and b:
        pa, pb = prim(a), prim(b)
        same = all(np.array_equal(x[1], y[1]) for x, y in zip(a, b))
        checks[name] = {"rerun": pa.tolist(), "existing": pb.tolist(), "logits_identical": same}
        print(f"核对 {name} 全部特征：本次重跑 {' '.join(f'{x:.5f}' for x in pa)}，已有结果 {' '.join(f'{x:.5f}' for x in pb)}，"
              f"logits 完全一样：{same}")
lg = load(new("lgbm_long7", (42,)))
if lg:
    checks["LightGBM 加长历史 种子 42"] = {"rerun": float(prim(lg)[0]), "dec01": 0.0455}
    print(f"核对 LightGBM 加长历史特征、种子 42：本次 {prim(lg)[0]:.4f}，12-01 那次 0.0455")
if missing:
    print("还没有结果：", "；".join(missing))
json.dump({"B": int(W.shape[0]), "rows": rows, "missing": missing, "checks": checks},
          open(HERE / "summary.json", "w"), ensure_ascii=False, indent=1)
