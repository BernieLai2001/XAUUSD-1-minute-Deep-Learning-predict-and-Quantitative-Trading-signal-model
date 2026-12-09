# 第 1 步（用过去哪些分钟）的结果图：和 lookback/plot.py 完全相同，只留用户 12-04 截图里的 5 个模型（summary.json 由 lookback/summary.json 筛出）
#   左图：主要指标比"现在的设置"高多少（大点 = 种子平均，小圈 = 每个种子，灰带 = ±0.0010 以内算差不多）
#   右图：方向 AUC 和按交易日重抽样的 95% 区间（整条横线在 0.5 右边才算能预测方向）
#   两个图各自一个横轴（不是双轴图）；颜色只有两种：灰 = 现在的设置，蓝 = 换一种取法（用 dataviz 的检查脚本验过）
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import blended_transform_factory as btf

plt.rcParams.update({"font.family": ["Arial", "Hiragino Sans GB"], "axes.unicode_minus": False})
HERE = Path(__file__).resolve().parent
# 用法：python plot_step1.py [汇总文件] [输出文件名] [标题]（不给就是原来的 summary.json → step1_chart.png）
S = json.load(open(HERE / (sys.argv[1] if len(sys.argv) > 1 else "summary.json")))
INK, INK2, GRID, AXIS, MID = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"
NEW, BASE = "#257de0", "#666666"
BOLD = [pe.withStroke(linewidth=0.7, foreground=INK)]      # 冬青黑体只有一种粗细能被 matplotlib 读到，用描边加粗

groups = []
for r in S["rows"]:
    if not groups or groups[-1][0] != r["model"]:
        groups.append((r["model"], []))
    groups[-1][1].append(r)
ticks, labels, heads, spans = [], [], [], []
y = 0.0
for model, rs in groups:
    heads.append((y, model))
    y += 1
    y0 = y
    for r in rs:
        r["y"] = y
        ticks.append(y)
        labels.append(r["short"] + (" (current)" if r["is_base"] else ""))
        y += 1
    spans.append((y0 - 0.5, y - 0.5))
    y += 0.6
ymax = y - 0.6

H = 0.26 * ymax + 2.3
fig = plt.figure(figsize=(14, H), dpi=150)
top, bottom = 1 - 1.55 / H, 0.75 / H
gs = fig.add_gridspec(1, 4, width_ratios=[5, 1.2, 4.2, 2.3], wspace=0.03, left=0.2, right=0.995, top=top, bottom=bottom)
axL, tL, axR, tR = [fig.add_subplot(gs[0, i]) for i in range(4)]
for a in (axL, tL, axR, tR):
    a.set_ylim(ymax + 0.2, -0.7)
for a in (tL, tR):
    a.axis("off")


def frame(ax, lo, hi, sign):
    ax.set_xlim(lo, hi)
    loc = MaxNLocator(nbins=8, steps=[1, 2, 5, 10])      # 刻度只用 1、2、5 的整倍数，标签的小数位按刻度间隔定，不会四舍五入出错
    tk = [t for t in loc.tick_values(lo, hi) if lo <= t <= hi]
    nd = int(np.ceil(-np.log10(tk[1] - tk[0]) - 1e-9))
    ax.set_xticks(tk)
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: "0" if sign and abs(v) < 1e-12 else (f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}")))
    for s0, s1 in spans:                        # 网格线只画在有数据的行（标题行留白）
        ax.vlines(tk, s0, s1, color=GRID, lw=0.6, zorder=0)
    for k in ("top", "right", "left"):
        ax.spines[k].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="x", colors=INK2, labelsize=9, length=0, pad=4)


# 左图：主要指标的差
vals = [d for r in S["rows"] for d in r["delta_seeds"]] + [0.001, -0.001]
pad = 0.12 * (max(vals) - min(vals))
frame(axL, min(vals) - pad, max(vals) + pad, True)
for s0, s1 in spans:
    axL.fill_betweenx([s0, s1], -0.001, 0.001, color=MID, lw=0, zorder=0.5)
    axL.vlines(0, s0, s1, color=AXIS, lw=0.9, zorder=1)
for r in S["rows"]:
    c = BASE if r["is_base"] else NEW
    if r["n"] > 1:
        axL.plot(r["delta_seeds"], [r["y"]] * r["n"], "o", ms=5, mfc="white", mec=c, mew=1.2, zorder=3)
    axL.plot(r["delta"], r["y"], "o", ms=8.5, mfc=c, mec="white", mew=1.6, zorder=4)
axL.set_yticks(ticks, labels)
axL.tick_params(axis="y", colors=INK, labelsize=9.5, length=0, pad=6)
axL.set_xlabel("Difference from the current setting (same model, only the lookback changes)", color=INK2, fontsize=9.5)
axL.set_title("Main metric: difference from the current setting\nGrey band = within ±0.0010, counts as about the same", loc="left", fontsize=10.5, color=INK, pad=8)
tf = btf(fig.transFigure, axL.transData)
rend = fig.canvas.get_renderer()
for (yh, m), (_, rs) in zip(heads, groups):
    t1 = fig.text(0.006, yh, m, transform=tf, ha="left", va="center", fontsize=10.5, color=INK, path_effects=BOLD)
    b = next(r for r in rs if r["is_base"])        # 标题后面用灰字写上基准的数（每组只写这一个数）
    x1 = fig.transFigure.inverted().transform((t1.get_window_extent(rend).x1, 0))[0]
    fig.text(x1 + 0.006, yh, f"Current setting: main metric {b['mean']:.4f}", transform=tf, ha="left", va="center",
             fontsize=9.5, color=INK2)

# 右图：方向 AUC 和 95% 区间
lo_all = min(r["dir_lo"] for r in S["rows"])
hi_all = max(r["dir_hi"] for r in S["rows"])
pad = 0.08 * (hi_all - lo_all)
frame(axR, min(lo_all, 0.5) - pad, max(hi_all, 0.5) + pad, False)
for s0, s1 in spans:
    axR.vlines(0.5, s0, s1, color=INK2, lw=1.0, zorder=1)
for r in S["rows"]:
    c = BASE if r["is_base"] else NEW
    axR.hlines(r["y"], r["dir_lo"], r["dir_hi"], color=c, lw=2, capstyle="round", zorder=3)
    axR.plot(r["dir_auc"], r["y"], "o", ms=8.5, mfc=c, mec="white", mew=1.6, zorder=4)
axR.set_yticks([])
axR.set_xlabel("Direction AUC (0.5 = guessing)", color=INK2, fontsize=9.5)
axR.set_title("Direction AUC: line = 95% interval\n(resampling trading days). Predicts direction\nonly if the whole line is right of 0.5", loc="left", fontsize=10.5, color=INK, pad=8)

# 两列判断（文字用文字颜色；"更好""更差""能预测方向"加粗）
for ax, key, strong in ((tL, "rule2", ("Better", "Worse")), (tR, "rule1", ("Predicts direction",))):
    for r in S["rows"]:
        t = r[key]
        ax.text(0.06, r["y"], t, ha="left", va="center", fontsize=9.5,
                color=INK if t in strong else INK2, path_effects=BOLD if t in strong else None)
    ax.set_title("Verdict", loc="left", fontsize=10.5, color=INK, pad=8, x=0.06)

fig.suptitle(sys.argv[3] if len(sys.argv) > 3 else "第 1 步 · 用过去哪些分钟：每个模型只和它自己现在的设置比（val1，19 个交易日，3 个种子）",
             x=0.006, y=1 - 0.18 / H, ha="left", va="top", fontsize=13, color=INK, path_effects=BOLD)
hd = [Line2D([], [], ls="", marker="o", ms=8.5, mfc=BASE, mec="white", mew=1.6, label="Current setting"),
      Line2D([], [], ls="", marker="o", ms=8.5, mfc=NEW, mec="white", mew=1.6, label="Other lookback"),
      Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=INK2, mew=1.2, label="Each seed (logistic regression has no randomness: 1 run)")]
fig.legend(handles=hd, loc="upper left", bbox_to_anchor=(0.006, 1 - 0.55 / H), ncol=3, frameon=False,
           fontsize=9.5, labelcolor=INK, handletextpad=0.3, columnspacing=1.6)
fig.text(0.006, 0.012, "* Logistic regression stops at 1,000 iterations; for this window 1 of 6 heads had not fully converged by then.", fontsize=9, color=INK2, ha="left", va="bottom")
out = HERE / (sys.argv[2] if len(sys.argv) > 2 else "step1_chart.png")
fig.savefig(out, dpi=150, facecolor="white")
print(out)
