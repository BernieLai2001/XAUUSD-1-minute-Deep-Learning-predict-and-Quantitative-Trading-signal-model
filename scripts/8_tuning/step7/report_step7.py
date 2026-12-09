# 第 7 步（训练数据量）汇总（由 step6/report_step6.py 改来；逻辑回归默认 = step6 重跑的那次）。原说明：第 6 步汇总（由 step3/report_step3.py 改来；逻辑回归 = step6/runs_lr，默认那次也是这里重跑的）。原说明：第 3 步汇总（由 step2/report_step2.py 改来）：和第 1 步的 report_es_partial.py 完全相同的算法和两条判断规则，只换了比较的设置
#   每个模型：默认（= 第 1 步的基准那次）/ 一次只改一个结构参数（arch.py）；逻辑回归没有结构可调，不在这一步
#   深度模型：第 1 步同样的早停（P = 10 个 epoch）→ step2/runs_es；逻辑回归：最多 1,000 次迭代 → features/runs；
#   LightGBM：连续 500 轮没有创新低才停 → step2/runs_lgbm
#   只用训练集和 val1，不碰 val2 和测试集 B；不改项目文件。用法：python report_step2.py → summary_step2.json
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
OLD = {}
FEATR = OLDS / "features" / "runs"
S2 = HERE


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
        f = (LCD / "runs_es" / f"{m}_{ {'conv1d': '60', 'lstm': '60', 'mlp': 'l7'}[m]}" if v == "full" else HERE / "runs_es" / f"{m}_{v}") / f"seed{s}.json"
        if not f.exists():
            return None
        r = json.load(open(f))
        sel = r["select"]["10"]
        out.append({"lg": np.load(f.with_suffix(".npz"))[f"step{sel['best_step']}"].astype(np.float64),
                    "recorded": sel["val1_primary"], "best": sel["best_step"] / r["steps_per_epoch"],
                    "stop": (sel["stop_step"] or r["ran_steps"]) / r["steps_per_epoch"], "hit_cap": sel["stop_step"] is None})
    return out


def lgbm(v, rule):
    out = []
    for s in S3:
        f = (LCD / "runs_lgbm_full" / "lgbm_l7" if v == "full" else HERE / "runs_lgbm" / f"lgbm_{v}") / f"seed{s}.json"
        if not f.exists():
            continue
        r = json.load(open(f))
        out.append({"lg": np.load(f.with_suffix(".npz"))[f"rule{rule}"].astype(np.float64),
                    "recorded": r[f"val1_primary_{rule}"], "best": [h[f"best_{rule}"] for h in r["heads"]],
                    "stop": [h[f"stop_{rule}"] for h in r["heads"]], "hit_cap": any(h["hit_cap"] for h in r["heads"])})
    return out


def lr(v):
    stem = (HERE.parent / "step6" if v == "full" else HERE) / "runs_lr" / f"logregL1_{v}" / "seed0"   # 最多 1,000 次迭代
    if not Path(f"{stem}.json").exists():
        return None
    r = json.load(open(f"{stem}.json"))
    heads = r.get("heads") or [json.loads(l) for l in open(M4) if '"model": "logreg"' in l and '"stage": "final"' in l][0]["heads"]
    return [{"lg": np.load(f"{stem}.npy").astype(np.float64), "recorded": r["val1_primary"],
             "converged": all(h["converged"] for h in heads), "n_iter": [h["n_iter"] for h in heads]}]


sys.path.insert(0, str(HERE))
import report_labels as RL  # noqa: E402
LAB = RL.LAB


def vs(m, f):
    return [(lab, (lambda v=v: f(v))) for v, lab in LAB[m]]


GROUPS = [
    ("逻辑回归", vs("lr", lr), LAB["lr"][0][1]),
    ("LightGBM", vs("lgbm", lambda v: lgbm(v, "500")), LAB["lgbm"][0][1]),
    ("Conv1D（60 分钟）", vs("conv1d", lambda v: deep("conv1d", v)), LAB["conv1d"][0][1]),
    ("单层 LSTM（60 分钟）", vs("lstm", lambda v: deep("lstm", v)), LAB["lstm"][0][1]),
    ("浅层神经网络（4.8）", vs("mlp", lambda v: deep("mlp", v)), LAB["mlp"][0][1]),
]


def prim(d):
    v = np.array([float(ex.primary(x["lg"], y1, pn)) for x in d])
    assert np.allclose(v, [x["recorded"] for x in d], atol=2e-4), v   # 用存下来的 logits 重算，应和训练时记录的一样
    return v


def summarize(groups):
    rows, missing = [], []
    for model, variants, cur in groups:
        data = {lab: f() for lab, f in variants}
        if not data[cur]:
            missing.append(f"{model}：{cur}（基准）")
            continue
        base_mean = float(prim(data[cur]).mean())
        for lab, _ in variants:
            d = data[lab]
            if not d:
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
                r2 = "默认设置"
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
if missing:
    print("还没有结果：", "；".join(missing))
bad = []
for v, lab in LAB["lr"]:
    d = lr(v)
    if d:
        n = sum(not h["converged"] for h in json.load(open((HERE.parent / "step6" if v == "full" else HERE) / "runs_lr" / f"logregL1_{v}" / "seed0.json"))["heads"])
        if n:
            bad.append(f"{lab} {n} 个")
note = ("注：逻辑回归最多迭代 1,000 次；到 1,000 次时还没完全收敛的头（6 个头中）：" + "、".join(bad) + "。") if bad else "注：逻辑回归最多迭代 1,000 次；所有设置的 6 个头都收敛了。"
print(note)
json.dump({"B": int(W.shape[0]), "rows": rows, "missing": missing, "lr_note": note},
          open(HERE / "summary_step7.json", "w"), ensure_ascii=False, indent=1)
