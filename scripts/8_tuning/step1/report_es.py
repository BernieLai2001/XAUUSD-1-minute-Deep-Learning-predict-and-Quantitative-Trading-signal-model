# 第 1 步（用过去哪些分钟）按新的"训练多久"规则汇总（2026-12-04 用户要求：一直跑到早停规则让它停）
#   深度模型：每 100 步看一次 val1 loss，连续 10 个 epoch 没有创新低才停，用 val1 loss 最低的那一步（learning_curve/runs_es，P = 10）
#   逻辑回归：跑到收敛（"15 分钟内 5 个点"原来有 1 个头到了 1,000 次上限，用 step1/runs/logregL1_m15_converged；另外两种原来就都收敛了）
#   LightGBM：每个头连续 500 轮没有创新低才停，用 val1 loss 最低的那一轮（learning_curve/runs_lgbm 的 rule500）；
#             另外按原来的"连续 50 轮"也算一遍（同一次训练里重放出来），放在对照里
#   两条判断规则和 lookback/report.py 完全相同（2026-12-03 用户同意）：
#     规则 2（主要指标）：均值比现在的设置高 0.0010 以上，并且每个种子都高于现在设置的均值 → 更好；均值低 0.0010 以上 → 更差；其他 → 差不多
#     规则 1（方向）：方向 AUC 按交易日重抽样的 95% 区间整个高于 0.5 → 能预测方向（19 个交易日有放回地抽 200 次，随机种子 0；每次先把种子平均）
#   基准 = 同一个模型现在的设置、用同一个新规则训练出来的结果
#   只用训练集和 val1，不碰 val2 和测试集 B；不改项目文件。用法：python report_es.py → summary_es.json
from pathlib import Path as _Path  # 仓库里的相对位置（调参时这里写的是本机临时文件夹的绝对路径）
_TUNE = _Path(__file__).resolve().parents[1]   # scripts/8_tuning
_ROOT = _TUNE.parents[1]   # 项目根目录
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LCD = HERE.parent / "learning_curve"
OLDS = Path(str(_TUNE / "early"))
ZOO, LBK = OLDS / "zoo", OLDS / "lookback"
src = open(ZOO / "zoo_report.py").read().split("def load_sets")[0]   # 复用 zoo_report.py 的数据、权重 W（B = 200，种子 0）和 dir_auc
g = {"__file__": str(ZOO / "zoo_report.py")}
sys.argv = ["x", "200"]
exec(src, g)
ex, y1, W, sm, dir_auc, pn = g["ex"], g["y1"], g["W"], g["sm"], g["dir_auc"], g["p_naive"]
M4 = Path(str(_ROOT / "results/m4/runs.jsonl"))
S3, SPE = (42, 43, 44), 905
OLD = {(r["model"], r["short"]): r for r in json.load(open(HERE / "summary.json"))["rows"]}   # 原来（旧停法）的第 1 步结果


def dir_auc_fast(p, Wm):
    """和 report_features.py 相同：方向 AUC（6 个头平均；同分算一半），一次算完 Wm 的每一行权重（每行 = 一次按交易日重抽样）"""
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


def deep(m, v):
    out = []
    for s in S3:
        f = LCD / "runs_es" / f"{m}_{v}" / f"seed{s}.json"
        if not f.exists():
            return None
        r = json.load(open(f))
        sel = r["select"]["10"]
        out.append({"lg": np.load(f.with_suffix(".npz"))[f"step{sel['best_step']}"].astype(np.float64),
                    "recorded": sel["val1_primary"], "best": sel["best_step"] / SPE,
                    "stop": (sel["stop_step"] or r["ran_steps"]) / SPE, "hit_cap": sel["stop_step"] is None})
    return out


def lgbm(v, rule):
    out = []
    for s in S3:
        f = LCD / "runs_lgbm_full" / f"lgbm_{v}" / f"seed{s}.json"
        if not f.exists():
            return None
        r = json.load(open(f))
        out.append({"lg": np.load(f.with_suffix(".npz"))[f"rule{rule}"].astype(np.float64),
                    "recorded": r[f"val1_primary_{rule}"], "best": [h[f"best_{rule}"] for h in r["heads"]],
                    "stop": [h[f"stop_{rule}"] for h in r["heads"]], "hit_cap": any(h["hit_cap"] for h in r["heads"])})
    return out


def lr(v):
    stem = HERE / "runs" / "logregL1_m15_converged" / "seed0" if v == "m15" else LBK / "runs" / f"logregL1_{v}" / "seed0"
    if not Path(f"{stem}.json").exists():
        return None
    r = json.load(open(f"{stem}.json"))
    heads = r.get("heads") or [json.loads(l) for l in open(M4) if '"model": "logreg"' in l and '"stage": "final"' in l][0]["heads"]
    return [{"lg": np.load(f"{stem}.npy").astype(np.float64), "recorded": r["val1_primary"],
             "converged": all(h["converged"] for h in heads), "n_iter": [h["n_iter"] for h in heads]}]


CUR1, M15, L7, A60 = "当前 1 分钟", "15 分钟内取 5 个点", "59 分钟内取 7 个点", "60 分钟全部"
W15, W30, W60 = "15 分钟", "30 分钟", "60 分钟"
# （模型，[(短写法, 读结果)]，基准）—— 顺序和名字与原来的 summary.json 相同
GROUPS = [
    ("逻辑回归（L1、C = 0.01）", [(CUR1, lambda: lr("cur")), (M15, lambda: lr("m15")), (L7, lambda: lr("l7"))], L7),
    ("LightGBM", [(CUR1, lambda: lgbm("cur", "500")), (M15, lambda: lgbm("m15", "500")), (L7, lambda: lgbm("l7", "500"))], L7),
    ("Conv1D", [(W15, lambda: deep("conv1d", "15")), (W30, lambda: deep("conv1d", "30")), (W60, lambda: deep("conv1d", "60"))], W60),
    ("单层 LSTM", [(W15, lambda: deep("lstm", "15")), (W30, lambda: deep("lstm", "30")), (W60, lambda: deep("lstm", "60"))], W60),
    ("浅层神经网络（4.8）", [(CUR1, lambda: deep("mlp", "cur")), (M15, lambda: deep("mlp", "m15")), (L7, lambda: deep("mlp", "l7")),
                          (A60, lambda: deep("mlp", "all60"))], L7),
]
EXTRA = [("LightGBM（原来的停法：连续 50 轮）", [(CUR1, lambda: lgbm("cur", "50")), (M15, lambda: lgbm("m15", "50")),
                                          (L7, lambda: lgbm("l7", "50"))], L7)]


def prim(d):
    v = np.array([float(ex.primary(x["lg"], y1, pn)) for x in d])
    assert np.allclose(v, [x["recorded"] for x in d], atol=2e-4), v   # 用存下来的 logits 重算，应和训练时记录的一样
    return v


def summarize(groups):
    rows, missing = [], []
    for model, variants, cur in groups:
        data = {lab: f() for lab, f in variants}
        if data[cur] is None:
            missing.append(f"{model}：{cur}（基准）")
            continue
        base_mean = float(prim(data[cur]).mean())
        for lab, _ in variants:
            d = data[lab]
            if d is None:
                missing.append(f"{model}：{lab}")
                continue
            v = prim(d)
            ps = [sm(x["lg"]) for x in d]
            est = float(np.mean([dir_auc(p) for p in ps]))
            bs = np.mean([dir_auc_fast(p, W) for p in ps], axis=0)
            for b in (0, 1, 2):                    # 快算法和 zoo_report.py 的 dir_auc（sklearn）逐个核对
                assert abs(bs[b] - np.mean([dir_auc(p, W[b]) for p in ps])) < 1e-10
            lo, hi = np.percentile(bs, [2.5, 97.5])
            dlt = float(v.mean() - base_mean)
            if lab == cur:
                r2 = "现在的设置"
            elif dlt > 0.0010 and (v > base_mean).all():
                r2 = "更好"
            elif dlt < -0.0010:
                r2 = "更差"
            else:
                r2 = "差不多"
            o = OLD.get((model, lab))
            rows.append({"model": model, "short": lab, "is_base": lab == cur, "base_name": "现在的设置",
                         "n": len(v), "seeds": v.tolist(), "mean": float(v.mean()),
                         "sd": float(v.std(ddof=1)) if len(v) > 1 else None, "base_mean": base_mean, "delta": dlt,
                         "delta_seeds": (v - base_mean).tolist(), "rule2": r2,
                         "dir_auc": est, "dir_lo": float(lo), "dir_hi": float(hi),
                         "rule1": "能预测方向" if lo > 0.5 else "和瞎猜分不开",
                         "train": [{k: x[k] for k in x if k not in ("lg", "recorded")} for x in d],
                         "old": None if o is None else {k: o[k] for k in ("mean", "delta", "rule2", "dir_auc", "dir_lo", "dir_hi", "rule1")}})
            r = rows[-1]
            sd = f" ± {r['sd']:.4f}" if r["sd"] is not None else "（1 次）"
            was = f"（原来 {o['mean']:.4f} {o['rule2']} / {o['rule1']}）" if o else ""
            print(f"{model:22s} {lab:12s} 主要指标 {r['mean']:.4f}{sd} [{' '.join(f'{x:.4f}' for x in v)}] 比基准 {dlt:+.4f} → {r2} | "
                  f"方向 AUC {est:.3f}（{lo:.3f}–{hi:.3f}）→ {r['rule1']} {was}", flush=True)
    return rows, missing


rows, missing = summarize(GROUPS)
print("--- 对照：LightGBM 按原来的停法（连续 50 轮），应和原来的结果一样")
extra, miss2 = summarize(EXTRA)
for r in extra:                                    # 同一次训练里重放出来的"50 轮"，应和原来那次 LightGBM 完全一样
    o = OLD.get(("LightGBM", r["short"]))
    if o:
        print(f"  {r['short']}：重放 {r['mean']:.6f}，原来 {o['mean']:.6f}，差 {r['mean'] - o['mean']:+.1e}")
if missing or miss2:
    print("还没有结果：", "；".join(missing + miss2))
json.dump({"B": int(W.shape[0]), "rows": rows, "extra_rows": extra, "missing": missing + miss2},
          open(HERE / "summary_es.json", "w"), ensure_ascii=False, indent=1)
