# 第 1 步 learning curve（早停 P = 10），每个种子单独一条线，画到它自己停下的地方（读 runs_es，不补跑）
#   每个模型两行：上 = val1 loss（越低越好），下 = val1 方向 AUC（0.5 = 瞎猜）；每一列 = 一种"用过去哪些分钟"
#   颜色 = 种子；实线 = val1，虚线 = 训练集（固定抽的 24,000 个样本）
#   ● = 选用的那一步（val1 loss 最低）；✕ = 停下的地方（选用之后连续 10 个 epoch 没有新低）
#   同一行的子图纵轴相同，方便横着比
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({"font.family": ["Arial", "Hiragino Sans GB"], "axes.unicode_minus": False})
HERE = Path(__file__).resolve().parent
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEEDC = {42: "#257de0", 43: "#f47230", 44: "#00b894"}
BOLD = [pe.withStroke(linewidth=0.7, foreground=INK)]
SPE = 905
ROWS = [("conv1d", "Conv1D", [("60", "60 min (current)"), ("15", "15 min"), ("30", "30 min")]),
        ("lstm", "1-layer LSTM", [("60", "60 min (current)"), ("15", "15 min"), ("30", "30 min")]),
        ("mlp", "Shallow NN (4.8)", [("l7", "7 pts in 59 min (current)"), ("cur", "Current min only"), ("m15", "5 pts in 15 min"),
                                   ("all60", "All 60 min")])]
NCOL = 4
fig, axes = plt.subplots(2 * len(ROWS), NCOL, figsize=(16, 2.55 * 2 * len(ROWS) + 1.4), dpi=130,
                         gridspec_kw={"hspace": 0.55, "wspace": 0.12, "left": 0.05, "right": 0.99,
                                      "top": 1 - 1.3 / (2.55 * 2 * len(ROWS) + 1.4), "bottom": 0.03})


def style(ax):
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color(AXIS)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=8, length=0, pad=3)


for r, (m, name, vs) in enumerate(ROWS):
    aL, aA = axes[2 * r], axes[2 * r + 1]
    xmax = 0
    ylo, yhi, alo, ahi = [], [], [], []
    for k in range(NCOL):
        if k >= len(vs):
            aL[k].axis("off"); aA[k].axis("off")
            continue
        v, lab = vs[k]
        for s in (42, 43, 44):
            e = json.load(open(HERE / "runs_es" / f"{m}_{v}" / f"seed{s}.json"))
            c, sel = e["curve"], e["select"]["10"]
            ep = np.array(c["step"]) / SPE
            i = c["step"].index(sel["best_step"])
            col = SEEDC[s]
            for key, ls in (("val1", "-"), ("train", "--")):
                kw = dict(color=col, lw=1.1 if key == "val1" else 0.9, alpha=1 if key == "val1" else 0.55,
                          dashes=(4, 2.5) if ls == "--" else (None, None))
                aL[k].plot(ep, c[f"{key}_loss"], ls, **kw)
                aA[k].plot(ep, c[f"{key}_dir_auc"], ls, **kw)
            for ax, y in ((aL[k], c["val1_loss"]), (aA[k], c["val1_dir_auc"])):
                ax.plot(ep[i], y[i], "o", ms=7, mfc=col, mec="white", mew=1.4, zorder=5)
                ax.plot(ep[-1], y[-1], "x", ms=8, mew=2.2, color=col, zorder=5)
            xmax = max(xmax, ep[-1])
            ylo.append(min(min(c["val1_loss"]), min(c["train_loss"]))); yhi.append(max(c["val1_loss"][3:] + c["train_loss"][3:]))
            alo.append(min(c["val1_dir_auc"])); ahi.append(max(c["train_dir_auc"]))
        aL[k].set_title(f"{name} · {lab}: loss", loc="left", fontsize=9.5, color=INK, path_effects=BOLD)
        aA[k].set_title(f"{name} · {lab}: direction AUC", loc="left", fontsize=9.5, color=INK, path_effects=BOLD)
        aA[k].axhline(0.5, color=INK2, lw=0.8, zorder=1)
    for k in range(len(vs)):
        for ax in (aL[k], aA[k]):
            style(ax)
            ax.set_xlim(0, xmax * 1.03)
        aL[k].set_ylim(min(ylo) - 0.003, max(yhi) + 0.003)
        aA[k].set_ylim(min(alo + [0.5]) - 0.005, max(ahi) + 0.005)
        if k:
            aL[k].set_yticklabels([]); aA[k].set_yticklabels([])
    aA[0].set_xlabel("epoch", fontsize=8, color=INK2)
fig.suptitle("Step 1 · Lookback: learning curves (one line per seed, drawn up to where early stopping stopped it; train and val1 only)",
             x=0.006, y=1 - 0.15 / fig.get_figheight(), ha="left", va="top", fontsize=13, color=INK, path_effects=BOLD)
leg = [Line2D([], [], color=SEEDC[s], lw=2, label=f"Seed {s}") for s in (42, 43, 44)] + [
       Line2D([], [], color=INK, lw=1.2, label="Solid = val1"),
       Line2D([], [], color=INK, lw=1, alpha=0.55, dashes=(4, 2.5), label="Dashed = training set (fixed 24,000 samples)"),
       Line2D([], [], ls="", marker="o", ms=7, mfc=INK, mec="white", label="Selected step (lowest val1 loss)"),
       Line2D([], [], ls="", marker="x", ms=8, mew=2.2, color=INK, label="Stopped (no new val1 low for 10 epochs)")]
fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.006, 1 - 0.55 / fig.get_figheight()), ncol=4, frameon=False,
           fontsize=9, labelcolor=INK2, handlelength=1.8, columnspacing=1.4)
out = HERE / (sys.argv[1] if len(sys.argv) > 1 else "learning_curves_step1_es_seeds_en.png")
fig.savefig(out, dpi=130, facecolor="white")
print(out)
