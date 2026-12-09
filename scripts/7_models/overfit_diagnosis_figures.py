# 过拟合原因诊断的汇总表和图（中文），读 results/overfit_diagnosis/runs/，写到 results/overfit_diagnosis/
#   python scripts/7_models/overfit_diagnosis_figures.py      （先运行 overfit_diagnosis.py）
# 表：tables.md（每个测试一张，3 个种子的均值 ± 标准差）；图：figures/诊断图*_*.png
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gold_dl.config import path
from gold_dl.plotting import BASE_STYLE, BLUE, FONT, INK, INK2, ORANGE

R = path("results", "overfit_diagnosis")
FIG = R / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(BASE_STYLE | {"font.family": FONT["zh"], "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                                  "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5})
GREEN, PURPLE, GREY = "#2e8b57", "#7b3fc4", "#8c959f"


def load(test, cfg):
    return [json.load(open(f)) for f in sorted((R / "runs" / test).glob(f"{cfg}_seed*.json"))]


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():.4f} ± {v.std(ddof=1):.4f}" if len(v) > 1 else f"{v.mean():.4f}"


def msi(v):
    v = np.asarray(v, float)
    return f"{v.mean():.0f} ± {v.std(ddof=1):.0f}"


def mcurve(rs, key):
    n = min(len(r["curve"][key]) for r in rs)
    a = np.array([r["curve"][key][:n] for r in rs])
    return np.array(rs[0]["curve"]["step"][:n]), a.mean(0), a.min(0), a.max(0)


def row(name, rs, extra=None):
    d = {"设置": name, "训练样本数": f"{rs[0]['n_train']:,}", "val1 主要指标": ms([r["val1_primary"] for r in rs]),
         "最好的一步": msi([r["best_step"] for r in rs]),
         "到最好时每个样本被看过的次数": f"{np.mean([r['passes_at_best'] for r in rs]):.2f}"}
    if "curve" in rs[0]:
        gap = [r["curve"]["val1"][r["curve"]["step"].index(r["best_step"])] - r["curve"]["train_eval"][r["curve"]["step"].index(r["best_step"])] for r in rs]
        d["最好时 val1 − 训练损失"] = ms(gap)
    return d | (extra or {})


base = load("base", "base")
md = []
TABLES = []   # (标题, 列名, 行) 给写文档用


def to_md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def table(title, rows):
    df = pd.DataFrame(rows).fillna("—")
    md.append(f"### {title}\n\n" + to_md(df) + "\n")
    TABLES.append({"title": title, "columns": list(df.columns), "rows": df.astype(str).values.tolist()})
    return df


# ---------- 测试 1 ----------
fr = [25, 50, 75, 100]
L1 = {f: (load("1", f"frac{f}") if f < 100 else base) for f in fr}
G1 = {f: load("1", f"lgbm_frac{f}") for f in fr}
if all(L1.values()) and all(G1.values()):
    table("测试 1：数据量", [row(f"LSTM，最近 {f}%", L1[f]) for f in fr] +
          [{"设置": f"LightGBM，最近 {f}%", "训练样本数": f"{G1[f][0]['n_train']:,}", "val1 主要指标": ms([r['val1_primary'] for r in G1[f]])} for f in fr])
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5))
    for rs, c, lab in ((L1, ORANGE, "单层 LSTM"), (G1, BLUE, "LightGBM")):
        m = [np.mean([r["val1_primary"] for r in rs[f]]) for f in fr]
        s = [np.std([r["val1_primary"] for r in rs[f]], ddof=1) for f in fr]
        ax[0].errorbar(fr, m, yerr=s, color=c, marker="o", capsize=3, label=lab)
    ax[0].set_xticks(fr); ax[0].set_xticklabels([f"{f}%" for f in fr]); ax[0].set_xlabel("训练集最近的比例")
    ax[0].set_ylabel("val1 主要指标（越高越好）"); ax[0].set_title("(a) 最好成绩"); ax[0].legend()
    m = [np.mean([r["best_step"] for r in L1[f]]) for f in fr]
    ax[1].plot(fr, m, color=ORANGE, marker="o")
    ax[1].set_xticks(fr); ax[1].set_xticklabels([f"{f}%" for f in fr]); ax[1].set_xlabel("训练集最近的比例")
    ax[1].set_ylabel("val1 损失最低的那一步"); ax[1].set_title("(b) LSTM 最好的一步出现在哪里")
    fig.tight_layout(); fig.savefig(FIG / "诊断图1_数据量.png", dpi=220); plt.close(fig)

# ---------- 测试 2 ----------
ks = [1, 5, 15, 60]
L2 = {k: (load("2", f"every{k}") if k > 1 else base) for k in ks}
if all(L2.values()):
    table("测试 2：样本重叠（每隔 k 个样本取 1 个）", [row(f"k = {k}", L2[k]) for k in ks])
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5))
    m = [np.mean([r["val1_primary"] for r in L2[k]]) for k in ks]
    s = [np.std([r["val1_primary"] for r in L2[k]], ddof=1) for k in ks]
    ax[0].errorbar(range(4), m, yerr=s, color=ORANGE, marker="o", capsize=3)
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels([f"k={k}\n{L2[k][0]['n_train']:,} 个" for k in ks])
    ax[0].set_ylabel("val1 主要指标"); ax[0].set_title("(a) 最好成绩")
    for k, c in zip(ks, [ORANGE, BLUE, GREEN, PURPLE]):
        x, mu, lo, hi = mcurve(L2[k], "val1")
        ax[1].plot(x, mu, color=c, label=f"k = {k}"); ax[1].fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
    ax[1].set_xlabel("训练步数"); ax[1].set_ylabel("val1 损失"); ax[1].set_title("(b) val1 损失曲线"); ax[1].legend()
    fig.tight_layout(); fig.savefig(FIG / "诊断图2_样本重叠.png", dpi=220); plt.close(fig)

# ---------- 测试 3 ----------
us = [8, 16, 32, 64]
L3 = {u: (load("3", f"units{u}") if u < 64 else base) for u in us}
if all(L3.values()):
    table("测试 3：模型大小（LSTM 单元数）", [row(f"{u} 个单元（{L3[u][0]['params']:,} 个参数）", L3[u]) for u in us])
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5))
    for u, c in zip(us, [BLUE, GREEN, PURPLE, ORANGE]):
        x, mu, lo, hi = mcurve(L3[u], "val1")
        ax[0].plot(x, mu, color=c, label=f"{u} 个单元"); ax[0].fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
        x, mu, lo, hi = mcurve(L3[u], "train_eval")
        ax[1].plot(x, mu, color=c, label=f"{u} 个单元")
    ax[0].set_title("(a) val1 损失"); ax[1].set_title("(b) 训练集损失（固定抽样）")
    for a in ax: a.set_xlabel("训练步数"); a.legend()
    ax[0].set_ylabel("损失")
    fig.tight_layout(); fig.savefig(FIG / "诊断图3_模型大小.png", dpi=220); plt.close(fig)

# ---------- 测试 4 ----------
lrs = ["0.001", "0.0003", "0.0001"]
L4 = {lr: (load("4", f"lr{lr}") if lr != "0.001" else base) for lr in lrs}
if all(L4.values()):
    table("测试 4：学习率", [row(f"学习率 {lr}（共 {L4[lr][0]['steps']:,} 步）", L4[lr]) for lr in lrs])
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5))
    for lr, c in zip(lrs, [ORANGE, PURPLE, BLUE]):
        for k, a in (("val1", ax[0]), ("train_eval", ax[1])):
            x, mu, lo, hi = mcurve(L4[lr], k)
            a.plot(x, mu, color=c, label=f"学习率 {lr}"); a.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
    ax[0].set_title("(a) val1 损失"); ax[1].set_title("(b) 训练集损失（固定抽样）")
    for a in ax: a.set_xlabel("训练步数"); a.legend()
    ax[0].set_ylabel("损失")
    fig.tight_layout(); fig.savefig(FIG / "诊断图4_学习率.png", dpi=220); plt.close(fig)

# ---------- 测试 5 ----------
sh = sorted((R / "runs" / "5").glob("shift4w_*_seed*.json"))
if sh:
    L5 = [json.load(open(f)) for f in sh]
    table("测试 5：标签整体平移 4 周（切断输入和标签的关系）", [row("真实标签", base), row("平移 4 周的标签", L5)])
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5))
    for rs, c, lab in ((base, ORANGE, "真实标签"), (L5, GREY, "平移 4 周")):
        for k, a in (("train_eval", ax[0]), ("val1", ax[1])):
            x, mu, lo, hi = mcurve(rs, k)
            a.plot(x, mu, color=c, label=lab); a.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
    ax[0].set_title("(a) 训练集损失（固定抽样）"); ax[1].set_title("(b) val1 损失")
    for a in ax: a.set_xlabel("训练步数"); a.legend()
    ax[0].set_ylabel("损失")
    fig.tight_layout(); fig.savefig(FIG / "诊断图5_平移标签.png", dpi=220); plt.close(fig)

# ---------- 测试 6a ----------
L6 = load("6a", "inner15d")
if L6:
    inner_best = [min(r["curve"]["inner"]) for r in L6]
    inner_step = [r["curve"]["step"][int(np.argmin(r["curve"]["inner"]))] for r in L6]
    table("测试 6a：训练期内部留出最后 15 个交易日", [row("训练期内部留出", L6, {"内部验证集损失最低的一步": msi(inner_step),
                                                                    "内部验证集最低损失": ms(inner_best)})])
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    for k, c, lab in (("train_eval", BLUE, "训练集（固定抽样）"), ("inner", GREEN, "内部验证集（训练期最后 15 天）"), ("val1", ORANGE, "val1")):
        x, mu, lo, hi = mcurve(L6, k)
        ax.plot(x, mu, color=c, label=lab); ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
    ax.set_xlabel("训练步数"); ax.set_ylabel("损失"); ax.legend(fontsize=6.5)
    fig.tight_layout(); fig.savefig(FIG / "诊断图6_同期留出.png", dpi=220); plt.close(fig)

# ---------- 测试 6b ----------
f6b = R / "runs" / "6b_adversarial.json"
if f6b.exists():
    a = json.load(open(f6b))
    table("测试 6b：对抗验证（LightGBM 区分两段时期，按交易日 5 折）", 
        [{"比较": {"train_vs_val1": "训练期 vs val1", "control_early_vs_late_train": "对照：训练集前段 vs 训练集最后 19 天"}[k],
          "AUC": f"{v['auc']:.3f}", "样本数": f"{v['n_a']:,} vs {v['n_b']:,}",
          "最能区分的特征（重要性占比）": "、".join(f"{n} {g:.0%}" for n, g in v["top_features"][:5])} for k, v in a.items()])

# ---------- 测试 7 ----------
G = ["price_change", "trend", "momentum", "volatility", "order_flow", "liquidity", "time"]
ZH = {"price_change": "价格变化", "trend": "趋势与趋势强度", "momentum": "动量", "volatility": "波动率", "order_flow": "订单流",
      "liquidity": "流动性", "time": "时间"}
L7 = {g: load("7", f"drop_{g}") for g in G}
if all(L7.values()):
    b = np.mean([r["val1_primary"] for r in base])
    table("测试 7：每次去掉一组特征", [row("全部特征", base)] + [row(f"去掉{ZH[g]}（剩 {L7[g][0]['n_features']} 个）", L7[g],
                                     {"相对全部特征的变化": f"{np.mean([r['val1_primary'] for r in L7[g]]) - b:+.4f}"}) for g in G])
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    d = [np.mean([r["val1_primary"] for r in L7[g]]) - b for g in G]
    s = [np.std([r["val1_primary"] for r in L7[g]], ddof=1) for g in G]
    ax.bar(range(len(G)), d, yerr=s, color=[BLUE if v > 0 else ORANGE for v in d], capsize=3)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(G))); ax.set_xticklabels([f"去掉\n{ZH[g]}" for g in G])
    ax.set_ylabel("val1 主要指标的变化\n（> 0 = 去掉后更好）")
    fig.tight_layout(); fig.savefig(FIG / "诊断图7_特征分组.png", dpi=220); plt.close(fig)

open(R / "tables.md", "w", encoding="utf-8").write("\n".join(md))
json.dump(TABLES, open(R / "tables.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\n".join(md))
