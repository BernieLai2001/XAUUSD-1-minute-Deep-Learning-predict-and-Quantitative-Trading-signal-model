# 第 7 步（训练数据量，由 step6 改来）。原说明：第 6 步learning curve（由 step3/lc_step3.py 改来）。原说明：第 3 步 learning curve：每个种子一条线，画到它自己停下的地方（和第 1 步的 lc_plot_es_seeds.py 同样的画法）
#   一个模型一张图；每种设置排成 3 列，每种设置两个子图：上 = loss（越低越好），下 = 方向 AUC（0.5 = 瞎猜）
#   颜色 = 种子；实线 = val1，虚线 = 训练集（固定抽的 24,000 个样本）
#   深度模型：● = 选用的那一步（val1 loss 最低），✕ = 停下的地方（之后连续 10 个 epoch 没有新低）
#   LightGBM：横轴 = 树的轮数；6 个头各自选各自的轮数、各自停，所以不画 ●；线画到 6 个头里最早停下的那一轮
#   用法：python lc_step2.py conv1d|lstm|mlp|lgbm
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({"font.family": ["Hiragino Sans GB", "Arial Unicode MS"], "axes.unicode_minus": False})
HERE = Path(__file__).resolve().parent
LCD = HERE.parent / "learning_curve"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEEDC = {42: "#257de0", 43: "#f47230", 44: "#00b894"}
BOLD = [pe.withStroke(linewidth=0.7, foreground=INK)]
SPE = 905
NAMES = {"conv1d": "Conv1D（60 分钟）", "lstm": "单层 LSTM（60 分钟）", "mlp": "浅层神经网络（4.8）", "lgbm": "LightGBM"}
BASE = {"conv1d": "conv1d_60", "lstm": "lstm_60", "mlp": "mlp_l7"}
m = sys.argv[1]
name = NAMES[m]
import report_labels as RL  # noqa: E402
VARS = RL.LAB[m]


def load(v, s):
    if m == "lgbm":
        f = (LCD / "runs_lgbm_full" / "lgbm_l7" if v == "full" else HERE / "runs_lgbm" / f"lgbm_{v}") / f"seed{s}.json"
    else:
        f = (LCD / "runs_es" / BASE[m] if v == "full" else HERE / "runs_es" / f"{m}_{v}") / f"seed{s}.json"
    return json.load(open(f)) if f.exists() else None


NR = 2 * ((len(VARS) + 2) // 3)
H = 2.3 * NR + 1.4
fig, axes = plt.subplots(NR, 3, figsize=(16, H), dpi=130,
                         gridspec_kw={"hspace": 0.6, "wspace": 0.1, "left": 0.05, "right": 0.99, "top": 1 - 1.3 / H, "bottom": 0.03})


def style(ax):
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color(AXIS)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=8, length=0, pad=3)


xmax, ylo, yhi, alo, ahi = 0, [], [], [], []
used = []
blown, peak, diverge = set(), {}, set()
for k, (v, lab) in enumerate(VARS):
    aL, aA = axes[2 * (k // 3), k % 3], axes[2 * (k // 3) + 1, k % 3]
    used += [aL, aA]
    got = False
    for s in (42, 43, 44):
        e = load(v, s)
        if e is None:
            continue
        got = True
        c, col = e["curve"], SEEDC[s]
        x = np.array(c["trees"]) if m == "lgbm" else np.array(c["step"]) / e["steps_per_epoch"]
        for key, ls in (("val1", "-"), ("train", "--")):
            kw = dict(color=col, lw=1.1 if key == "val1" else 0.9, alpha=1 if key == "val1" else 0.55,
                      dashes=(4, 2.5) if ls == "--" else (None, None))
            aL.plot(x, c[f"{key}_loss"], ls, **kw)
            aA.plot(x, c[f"{key}_dir_auc"], ls, **kw)
        if m != "lgbm":
            i = c["step"].index(e["select"]["10"]["best_step"])
            for ax, y in ((aL, c["val1_loss"]), (aA, c["val1_dir_auc"])):
                ax.plot(x[i], y[i], "o", ms=6.5, mfc=col, mec="white", mew=1.3, zorder=5)
                ax.plot(x[-1], y[-1], "x", ms=7, mew=2, color=col, zorder=5)
        xmax = max(xmax, x[-1])
        sk = 3 if m != "lgbm" else 0
        ylo.append(min(min(c["val1_loss"]), min(c["train_loss"])))
        top = max(c["val1_loss"][sk:] + c["train_loss"][sk:])
        if top > 1.3:                                  # 超出纵轴：不让它决定纵轴，在子图里写出来（训练集也涨 = 训练发散；只有 val1 涨 = 严重过拟合）
            blown.add(k)
            peak[k] = max(peak.get(k, 0), top)
            if max(c["train_loss"][sk:]) > 1.3:
                diverge.add(k)
        else:
            yhi.append(top)
        alo.append(min(c["val1_dir_auc"])); ahi.append(max(c["train_dir_auc"]))
    aL.set_title(f"{lab}：loss", loc="left", fontsize=9.5, color=INK, path_effects=BOLD)
    aA.set_title(f"{lab}：方向 AUC", loc="left", fontsize=9.5, color=INK, path_effects=BOLD)
    aA.axhline(0.5, color=INK2, lw=0.8, zorder=1)
    if not got:
        aL.text(0.5, 0.5, "还没跑完", transform=aL.transAxes, ha="center", color=INK2)
for k in blown:
    axes[2 * (k // 3), k % 3].text(0.98, 0.92, (f"训练发散：loss 最高涨到 {peak[k]:.1f}，超出纵轴（画到上限为止）" if k in diverge else f"严重过拟合：val1 loss 最高涨到 {peak[k]:.1f}，超出纵轴\n（训练集 loss 一直在降）"),
                                   transform=axes[2 * (k // 3), k % 3].transAxes, ha="right", va="top", fontsize=8.5, color=INK)
for j, ax in enumerate(used):
    style(ax)
    ax.set_xlim(0, xmax * 1.03)
    if j % 2 == 0:
        ax.set_ylim(min(ylo) - 0.003, max(yhi) + 0.003)
    else:
        ax.set_ylim(min(alo + [0.5]) - 0.005, max(ahi) + 0.005)
    if (j // 2) % 3:
        ax.set_yticklabels([])
for k in range(len(VARS), NR // 2 * 3):
    axes[2 * (k // 3), k % 3].axis("off"); axes[2 * (k // 3) + 1, k % 3].axis("off")
axes[-1, 0].set_xlabel("树的轮数" if m == "lgbm" else "epoch", fontsize=8, color=INK2)
fig.suptitle(f"第 7 步 · 训练数据量：{name} 的 learning curve（每个种子一条线，画到它停下的地方；只用训练集和 val1）",
             x=0.006, y=1 - 0.15 / H, ha="left", va="top", fontsize=13, color=INK, path_effects=BOLD)
leg = [Line2D([], [], color=SEEDC[s], lw=2, label=f"种子 {s}") for s in (42, 43, 44)] + [
       Line2D([], [], color=INK, lw=1.2, label="实线 = val1"),
       Line2D([], [], color=INK, lw=1, alpha=0.55, dashes=(4, 2.5), label="虚线 = 训练集")]
if m == "lgbm":
    leg.append(Line2D([], [], ls="", label="线画到 6 个头里最早停下的那一轮；每个头各自选 val1 loss 最低的一轮"))
else:
    leg += [Line2D([], [], ls="", marker="o", ms=7, mfc=INK, mec="white", label="圆点 = 选用的那一步（val1 loss 最低）"),
            Line2D([], [], ls="", marker="x", ms=7, mew=2, color=INK, label="叉 = 停下的地方（之后连续 10 个 epoch 没有新低）")]
fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.006, 1 - 0.55 / H), ncol=7, frameon=False,
           fontsize=9, labelcolor=INK2, handlelength=1.8, columnspacing=1.4)
out = HERE / f"lc_step7_{m}.png"
fig.savefig(out, dpi=130, facecolor="white")
print(out)
