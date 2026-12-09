# 画特征测试的图（读 report_features.py 生成的 summary.json）
#   上图：主要指标比"现在的设置"高多少。每一格 = 一个模型 × 一种改法；格子里写差值和判断
#         颜色按判断（规则 2）：蓝 = 更好，红 = 更差，灰 = 差不多；蓝和红按差多少分 3 档深浅（发散色：两种色相 + 灰色中点）
#   下图：方向 AUC 和按交易日重抽样的 95% 区间；蓝底 = 整个区间高于 0.5（规则 1：能预测方向）
#   格子里的文字都用文字颜色（不用系列色）；判断写成文字，不靠颜色单独表达
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update({"font.family": ["Hiragino Sans GB", "Arial Unicode MS"], "axes.unicode_minus": False})
HERE = Path(__file__).resolve().parent
S = json.load(open(HERE / "summary.json"))
INK, INK2, BORDER, MID = "#191919", "#666666", "#e7e7e7", "#efefef"
BOLD = [pe.withStroke(linewidth=0.7, foreground=INK)]      # 冬青黑体只有一种粗细能被 matplotlib 读到，用描边加粗


# ---- 颜色：蓝色用参考色板的 100 / 250 / 400 三档；红色在 OKLab 里从白色往 #ec4647 混，亮度对齐蓝色的三档 ----
def _lin(c):
    c = c / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055) * 255


M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
               [0.0883024619, 0.2817188376, 0.6299787005]])
M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
               [0.0259040371, 0.7827717662, -0.8086757660]])


def oklab(h):
    return M2 @ np.cbrt(M1 @ _lin(np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)))


def hexof(lab):
    rgb = _srgb(np.linalg.solve(M1, np.linalg.solve(M2, lab) ** 3))
    return "#" + "".join(f"{int(round(v)):02x}" for v in rgb)


def tint(base, L):
    w, b = oklab("#ffffff"), oklab(base)
    return hexof(w + (w[0] - L) / (w[0] - b[0]) * (b - w))


BLUE = ["#cce3fd", "#84b9f3", "#338ced"]
RED = [tint("#ec4647", oklab(c)[0]) for c in BLUE]
CUTS = [0.0025, 0.0050]                                     # 3 档：0.0010–0.0025 / 0.0025–0.0050 / 0.0050 以上


def level(d):
    return int(np.searchsorted(CUTS, abs(d)))


def lum(h):
    c = _lin(np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float))
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


for c in BLUE + RED + [MID]:                                # 格子里的字（#191919）和底色的对比度至少 4.5
    assert (lum(c) + 0.05) / (lum(INK) + 0.05) >= 4.5, c

# ---- 数据 ----
models = []
import sys                                                  # 行的顺序固定（和 report_features.py 相同），没跑完的格子也留着
sys.path.insert(0, str(HERE))
import common as C
for r in S["rows"]:
    if r["model"] not in models:
        models.append(r["model"])
vars_ = [("full", "")] + [(f"drop_{g}", f"去掉{C.GROUP_ZH[g]}") for g in C.GROUPS] + [("long7", "加 7 个长历史特征")]
R = {(r["model"], r["var"]): r for r in S["rows"]}
NAMES = {"逻辑回归（L1、C = 0.01）": "逻辑回归\n（L1、C = 0.01）", "浅层神经网络（4.8）": "浅层神经网络\n（4.8）",
         "小型 Transformer": "小型\nTransformer", "单层 LSTM": "单层\nLSTM", "双向 LSTM": "双向\nLSTM"}
COUNT = {f"drop_{g}": n for g, n in (("price_change", 4), ("trend", 5), ("momentum", 4), ("volatility", 2),
                                      ("order_flow", 5), ("liquidity", 2), ("time", 11))}


def row_label(v, short):
    if v == "full":
        return "现在的设置（全部 33 个）"
    if v in COUNT:
        return f"{short}（{COUNT[v]} 个）"
    return short


nr, nc = len(vars_), len(models)
W_IN, LEFT_IN, RIGHT_IN = 14.0, 2.35, 0.15
cw = (W_IN - LEFT_IN - RIGHT_IN) / nc                       # 每格宽（英寸）
RH = 0.50                                                   # 每格高（英寸）
HEAD, T1, T2, GAP, TOP = 0.62, 0.95, 0.70, 0.45, 0.62
H = TOP + T1 + HEAD + nr * RH + GAP + T2 + HEAD + nr * RH + 0.25
fig = plt.figure(figsize=(W_IN, H), dpi=150)


def panel(y_top_in):
    """在图上从 y_top_in（英寸，从上往下量）开始放一个 nr × nc 的格子图；数据坐标：x = 列，y = 行（向下）"""
    h = HEAD + nr * RH
    ax = fig.add_axes([LEFT_IN / W_IN, 1 - (y_top_in + h) / H, (W_IN - LEFT_IN - RIGHT_IN) / W_IN, h / H])
    ax.set_xlim(0, nc)
    ax.set_ylim(nr, -HEAD / RH)
    ax.axis("off")
    for j, m in enumerate(models):
        ax.text(j + 0.5, -HEAD / RH / 2, NAMES.get(m, m), ha="center", va="center", fontsize=10, color=INK,
                path_effects=BOLD, linespacing=1.15)
    for i, (v, short) in enumerate(vars_):
        ax.text(-0.06, i + 0.5, row_label(v, short), ha="right", va="center", fontsize=10, color=INK,
                transform=ax.transData, clip_on=False, path_effects=BOLD if v == "full" else None)
    return ax


def cell(ax, i, j, fill, lines):
    g = 0.035                                              # 格子之间留白（约 2 像素）
    ax.add_patch(Rectangle((j + g, i + g * cw / RH), 1 - 2 * g, 1 - 2 * g * cw / RH, facecolor=fill,
                           edgecolor=BORDER if fill == "#ffffff" else fill, lw=0.8))
    n = len(lines)
    for k, (t, size, bold) in enumerate(lines):
        ax.text(j + 0.5, i + 0.5 + (k - (n - 1) / 2) * 0.30, t, ha="center", va="center", fontsize=size, color=INK,
                path_effects=BOLD if bold else None)


# ---- 上图：主要指标 ----
y0 = TOP
fig.text(LEFT_IN / W_IN * 0.03, 1 - (y0 + 0.18) / H, "主要指标：比现在的设置高多少", fontsize=11.5, color=INK,
         path_effects=BOLD, va="top")
fig.text(LEFT_IN / W_IN * 0.03, 1 - (y0 + 0.47) / H,
         "格子里：上面是差值（3 个种子的平均；逻辑回归没有随机性，只有 1 次），下面是判断。"
         "更好 = 高 0.0010 以上并且每个种子都更高；更差 = 低 0.0010 以上；其他 = 差不多",
         fontsize=9.5, color=INK2, va="top")
# 图例：红 3 档、灰、蓝 3 档
lx, ly = LEFT_IN / W_IN * 0.03, 1 - (y0 + 0.80) / H
items = [(RED[2], "更差：低 0.0050 以上"), (RED[1], "低 0.0025–0.0050"), (RED[0], "低 0.0010–0.0025"), (MID, "差不多"),
         (BLUE[0], "更好：高 0.0010–0.0025"), (BLUE[1], "高 0.0025–0.0050"), (BLUE[2], "高 0.0050 以上")]
rend = fig.canvas.get_renderer()
for c, t in items:
    fig.patches.append(Rectangle((lx, ly - 0.06 / H), 0.20 / W_IN, 0.16 / H, transform=fig.transFigure,
                                 facecolor=c, edgecolor=c))
    tx = fig.text(lx + 0.26 / W_IN, ly + 0.02 / H, t, fontsize=9.5, color=INK2, va="center")
    lx = fig.transFigure.inverted().transform((tx.get_window_extent(rend).x1, 0))[0] + 0.28 / W_IN
ax1 = panel(y0 + T1)
for i, (v, _) in enumerate(vars_):
    for j, m in enumerate(models):
        r = R.get((m, v))
        if r is None:
            cell(ax1, i, j, "#ffffff", [("还没跑完", 9, False)])
        elif r["is_base"]:
            cell(ax1, i, j, "#ffffff", [(f"{r['mean']:.4f}", 10.5, True), ("现在的主要指标", 8.5, False)])
        else:
            fill = {"更好": BLUE, "更差": RED}.get(r["rule2"])
            fill = MID if fill is None else fill[level(r["delta"])]
            cell(ax1, i, j, fill, [(f"{r['delta']:+.4f}", 10.5, True), (r["rule2"], 9, r["rule2"] != "差不多")])

# ---- 下图：方向 ----
y1 = y0 + T1 + HEAD + nr * RH + GAP
fig.text(LEFT_IN / W_IN * 0.03, 1 - (y1 + 0.18) / H, "方向 AUC 和 95% 区间（按交易日重抽样，0.5 = 瞎猜）", fontsize=11.5,
         color=INK, path_effects=BOLD, va="top")
fig.text(LEFT_IN / W_IN * 0.03, 1 - (y1 + 0.47) / H, "蓝底 = 整个区间都高于 0.5，才算能预测方向；白底 = 和瞎猜分不开",
         fontsize=9.5, color=INK2, va="top")
ax2 = panel(y1 + T2)
for i, (v, _) in enumerate(vars_):
    for j, m in enumerate(models):
        r = R.get((m, v))
        if r is None:
            cell(ax2, i, j, "#ffffff", [("还没跑完", 9, False)])
            continue
        ok = r["rule1"] == "能预测方向"
        lines = [(f"{r['dir_auc']:.3f}" + ("  能预测方向" if ok else ""), 10.5, ok),
                 (f"{r['dir_lo']:.3f}–{r['dir_hi']:.3f}", 8.5, False)]
        cell(ax2, i, j, BLUE[1] if ok else "#ffffff", lines)

fig.suptitle("特征：每个模型只和它自己现在的设置（全部 33 个特征）比（val1，19 个交易日，3 个种子）",
             x=LEFT_IN / W_IN * 0.03, y=1 - 0.16 / H, ha="left", va="top", fontsize=13, color=INK, path_effects=BOLD)
out = HERE / "features_chart.png"
fig.savefig(out, dpi=150, facecolor="white")
print(out, "| red steps:", RED)
