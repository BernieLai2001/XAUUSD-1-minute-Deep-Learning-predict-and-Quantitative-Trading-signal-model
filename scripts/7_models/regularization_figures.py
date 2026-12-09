# 正则化测试的汇总表和图（中文），读 results/regularization/runs/，写到 results/regularization/
#   python scripts/7_models/regularization_figures.py      （先运行 regularization_test.py）
# 表：tables.md / tables.json（3 个种子的均值 ± 标准差，和基准的差，判断）；图：figures/正则化图1_各方法强度.png
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gold_dl.config import path
from gold_dl.plotting import BASE_STYLE, BLUE, FONT, INK2, ORANGE

R = path("results", "regularization")
FIG = R / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(BASE_STYLE | {"font.family": FONT["zh"], "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                                  "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7})
GREEN, PURPLE, GREY, RED = "#2e8b57", "#7b3fc4", "#8c959f", "#c0392b"
SEEDS = [42, 43, 44]
THRESH = 0.0010
MODELS = {"lstm": "单层 LSTM", "conv1d": "Conv1D"}
METHODS = [("dropout", "输出层前 dropout", [0.1, 0.2, 0.3, 0.5]),
           ("sdrop", "输入端整条丢特征", [0.1, 0.2, 0.3]),
           ("l2", "L2", [1e-5, 1e-4, 1e-3, 3e-3, 1e-2]),
           ("adamw", "AdamW 权重衰减", [0.01, 0.1, 1.0, 3.0, 10.0]),
           ("noise", "输入加高斯噪声", [0.05, 0.1, 0.2]),
           ("ema", "权重平均（EMA）", [0.99, 0.999])]


def load(m, cfg):
    return [json.load(open(R / "runs" / m / f"{cfg}_seed{s}.json")) for s in SEEDS]


def prim(rs):
    return np.array([r["val1_primary"] for r in rs])


def softmax(l):
    e = np.exp(l - l.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


base = {m: prim(load(m, "base")) for m in MODELS}


def verdict(v, b):
    d = v.mean() - b.mean()
    return d, ("有用" if d > THRESH and (v > b.mean()).all() else ("有害" if d < -THRESH else "没用"))


ms = lambda v: f"{v.mean():.4f} ± {v.std(ddof=1):.4f}"
TABLES, md = [], []


def table(title, cols, rows):
    TABLES.append({"title": title, "columns": cols, "rows": rows})
    md.append(f"### {title}\n\n| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n" +
              "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n")


# ---------- 表 1：每种方法单独加 ----------
rows = [["不加正则化（基准）", "—"] + sum([[ms(base[m]), "—", f"{np.mean([r['best_step'] for r in load(m, 'base')]):.0f}"] for m in MODELS], [])]
for key, zh, vals in METHODS:
    for v in vals:
        cfg = f"{key}{v:g}"
        row = [zh, f"{v:g}"]
        for m in MODELS:
            rs = load(m, cfg)
            d, vd = verdict(prim(rs), base[m])
            row += [ms(prim(rs)), f"{d:+.4f}（{vd}）", f"{np.mean([r['best_step'] for r in rs]):.0f}"]
        rows.append(row)
table("测试 R1：每次只加一种正则化（val1 主要指标，3 个种子）",
      ["方法", "强度"] + sum([[f"{MODELS[m]}", f"{MODELS[m]} 和基准的差", f"{MODELS[m]} 最好的一步"] for m in MODELS], []), rows)

# ---------- 表 2：组合 ----------
ZHK = {"adamw": "AdamW ", "dropout": "dropout ", "l2": "L2 ", "sdrop": "整条丢特征 ", "ema": "EMA ", "noise": "噪声 "}


def combo_zh(cfg):
    out = []
    for part in cfg.split("+"):
        k = next(k for k in sorted(ZHK, key=len, reverse=True) if part.startswith(k))
        out.append(ZHK[k] + f"{float(part[len(k):]):g}")
    return " + ".join(out)


S = json.load(open(R / "summary.json"))
rows = []
for m in MODELS:
    for r in S[m]["rows"]:
        if r["step"] == 2:
            rs = load(m, r["config"])
            d, vd = verdict(prim(rs), base[m])
            rows.append([MODELS[m], combo_zh(r["config"]), ms(prim(rs)), f"{d:+.4f}（{vd}）",
                         f"{r['beats_best_single_by']:+.4f}"])
table("测试 R2：第 1 步里有用的方法各取最好的强度，全部合在一起（val1，3 个种子）",
      ["模型", "组合", "val1 主要指标", "和基准的差", "和单独最好的方法的差"], rows)

# ---------- 表 2b：以 L2 1e-3 为底，每次只多加一种 ----------
PAIRS = {"lstm": ["l20.001+sdrop0.3", "dropout0.5+l20.001"],
         "conv1d": ["l20.001+sdrop0.2", "dropout0.3+l20.001", "ema0.99+l20.001", "l20.001+noise0.05"]}
rows = []
for m in MODELS:
    l2 = prim(load(m, "l20.001"))
    rows.append([MODELS[m], "只用 L2 1e-3", ms(l2), "—", "—"])
    for cfg in PAIRS[m]:
        v = prim(load(m, cfg))
        d = v.mean() - l2.mean()
        vd = "有用" if d > THRESH and (v > l2.mean()).all() else ("有害" if d < -THRESH else "没用")
        rows.append([MODELS[m], combo_zh(cfg), ms(v), f"{d:+.4f}（{vd}）", f"{np.mean([r['best_step'] for r in load(m, cfg)]):.0f}"])
table("测试 R2b：以 L2 1e-3 为底，每次只多加一种（val1，3 个种子）",
      ["模型", "设置", "val1 主要指标", "和只用 L2 的差", "最好的一步"], rows)

# ---------- 表 3：集成 ----------
rows = []
for m in MODELS:
    for cfg, zh in (("base", "不加正则化"), ("l20.001", "L2 1e-3")):
        lg = [np.load(R / "runs" / m / f"{cfg}_seed{s}.npy") for s in SEEDS]
        y = None
        from gold_dl import experiment as ex
        from gold_dl.evaluation import naive_probs
        if "arr" not in globals():
            arr, _ = ex.load()
            p_naive = naive_probs(arr["y_train"])
        p = np.mean([softmax(l) for l in lg], axis=0)
        e = float(ex.primary(np.log(np.clip(p, 1e-12, 1)), arr["y_val1"], p_naive))
        single = prim(load(m, cfg))
        rows.append([MODELS[m], zh, ms(single), f"{e:.4f}", f"{e - single.mean():+.4f}"])
table("测试 R3：3 个种子的概率取平均（集成）", ["模型", "设置", "单个模型（3 个种子的均值 ± 标准差）", "3 个模型取平均", "提高"], rows)

# ---------- 图 ----------
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=False)
cols = [ORANGE, PURPLE, BLUE, GREEN, GREY, RED]
for ax, m in zip(axs, MODELS):
    for (key, zh, vals), c in zip(METHODS, cols):
        d = [prim(load(m, f"{key}{v:g}")).mean() - base[m].mean() for v in vals]
        s = [prim(load(m, f"{key}{v:g}")).std(ddof=1) for v in vals]
        x = np.arange(len(vals))
        ax.errorbar(np.linspace(0, 1, len(vals)), d, yerr=s, color=c, marker="o", ms=3, capsize=2, lw=1.2, label=zh)
    ax.axhspan(-THRESH, THRESH, color=GREY, alpha=0.15, lw=0)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["最弱", "最强"])
    ax.set_xlabel("每种方法的强度（从弱到强，具体数值见表）")
    ax.set_title(f"({'ab'[list(MODELS).index(m)]}) {MODELS[m]}（基准 {base[m].mean():.4f}）")
axs[0].set_ylabel("val1 主要指标和基准的差\n（灰色带 = ±0.0010，带内算没用）")
axs[1].legend(loc="lower left", fontsize=6.3)
fig.tight_layout(); fig.savefig(FIG / "正则化图1_各方法强度.png", dpi=220); plt.close(fig)

open(R / "tables.md", "w", encoding="utf-8").write("\n".join(md))
json.dump(TABLES, open(R / "tables.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\n".join(md))
