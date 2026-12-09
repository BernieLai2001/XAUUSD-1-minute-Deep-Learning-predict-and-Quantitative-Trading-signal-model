# LightGBM 的 learning curve（随树的轮数变化），第 1 步的 3 种取法（读 lgbm_lc.py 的结果）
#   上面两个子图：左 = loss（越低越好），右 = 方向 AUC（0.5 = 瞎猜）；两个子图各自一个纵轴（不是双轴图）
#     实线 = val1，虚线 = 训练集（固定抽的 24,000 个样本）；每条线是 3 个种子的平均；6 个头合起来算（和深度模型的 learning curve 同一个算法）
#     所有线都画到"每种取法、每个种子、每个头都还有树"的那一轮为止，所以一样长
#   左下：每个点 = 一个种子里一个头最后选用的轮数（val1 loss 最低）；空心 = 原来的规则（连续 50 轮没有新低就停），实心 = 新规则（连续 500 轮）
#   LightGBM 每一轮给 3 个类别（涨、跌、不动）各加 1 棵小树；"50""500"都是按轮数算的
#   用法：python lgbm_lc_plot.py [输出文件名]
from pathlib import Path as _Path  # 仓库里的相对位置（调参时这里写的是本机临时文件夹的绝对路径）
_TUNE = _Path(__file__).resolve().parents[1]   # scripts/8_tuning
_ROOT = _TUNE.parents[1]   # 项目根目录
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
sys.path.insert(0, str(_ROOT / "src"))
from gold_dl import experiment as ex
from gold_dl.evaluation import naive_probs

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]       # 和 lc_plot.py 相同的颜色顺序（现在的设置 = 第 1 个颜色）
BOLD = [pe.withStroke(linewidth=0.7, foreground=INK)]
VARS = [("l7", "7 points in 59 min (current)", "7 pts in 59 min"), ("cur", "Current minute only", "Current min"),
        ("m15", "5 points in 15 min", "5 pts in 15 min")]
OUTNAME = sys.argv[1] if len(sys.argv) > 1 else "learning_curve_lgbm_step1_en.png"

arr, _ = ex.load()
pn = naive_probs(arr["y_train"])


def naive_loss(y):
    lp = np.log(np.broadcast_to(pn, (len(y),) + pn.shape))
    m = y >= 0
    return float(-np.take_along_axis(lp, np.maximum(y, 0)[..., None], -1)[..., 0][m].mean())


NV = naive_loss(arr["y_val1"])
NT = float(np.mean([naive_loss(arr["y_train"][np.sort(np.random.default_rng(s).choice(len(arr["end_train"]), 24000, replace=False))])
                    for s in (42, 43, 44)]))

runs = {}
for v, _, _ in VARS:
    fs = [HERE / "runs_lgbm_full" / f"lgbm_{v}" / f"seed{s}.json" for s in (42, 43, 44)]
    got = [json.load(open(f)) for f in fs if f.exists()]
    if got:
        runs[v] = got
common = min(len(r["curve"]["trees"]) for rs in runs.values() for r in rs)
print("画到第", runs[next(iter(runs))][0]["curve"]["trees"][common - 1], "轮；每次的长度",
      {v: [len(r["curve"]["trees"]) * 10 for r in rs] for v, rs in runs.items()})

H = 7.4
fig = plt.figure(figsize=(14, H), dpi=150)
gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1.35], hspace=0.42, wspace=0.16, left=0.16, right=0.985,
                      top=1 - 1.5 / H, bottom=0.55 / H)
axL, axR, axS = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0])
axT = fig.add_subplot(gs[1, 1])
axT.axis("off")


def style(ax, ygrid=True):
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color(AXIS)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=8.5, length=0, pad=4)


lo_y, hi_y, xmax = [], [], 0
ylabels = []
for k, (v, lab, short) in enumerate(VARS):
    if v not in runs:
        continue
    rs, c = runs[v], SLOTS[k]
    x = np.array(rs[0]["curve"]["trees"][:common])
    for key, ls in (("val1", "-"), ("train", "--")):
        loss = np.mean([r["curve"][f"{key}_loss"][:common] for r in rs], axis=0)
        auc = np.mean([r["curve"][f"{key}_dir_auc"][:common] for r in rs], axis=0)
        axL.plot(x, loss, ls, color=c, lw=1.5, dashes=(4, 2.5) if ls == "--" else (None, None))
        axR.plot(x, auc, ls, color=c, lw=1.5, dashes=(4, 2.5) if ls == "--" else (None, None))
        lo_y.append(loss.min())
        hi_y.append(loss.max())
    for j, (rule, filled) in enumerate((("50", False), ("500", True))):   # 下面的点：每个种子、每个头选用的轮数
        yy = -(2 * k + j)
        b = [h[f"best_{rule}"] for r in rs for h in r["heads"]]
        jit = np.random.default_rng(0).uniform(-0.22, 0.22, len(b))
        axS.plot(b, yy + jit, "o", ms=4.6, mfc=c if filled else "white", mec=c, mew=1.1, alpha=0.9, ls="")
        ylabels.append((yy, f"{short} · {'old: 50 rounds' if rule == '50' else 'new: 500 rounds'}"))
        xmax = max(xmax, max(b))
xmax = max(xmax, x[-1])
lo, hi = min(lo_y + [NV, NT]), max(hi_y + [NV, NT])
pad = 0.08 * (hi - lo)
axL.set_ylim(lo - pad, hi + pad)
for ax in (axL, axR, axS):
    ax.set_xlim(0, xmax * 1.03)
for yv, t in ((NV, "guessing: val1"), (NT, "guessing: train")):
    axL.axhline(yv, color=INK2, lw=0.9, ls=(0, (1, 2)), zorder=1)
    axL.text(xmax * 1.03, yv, t + f" {yv:.3f}", ha="right", va="bottom", fontsize=8, color=INK2)
axR.axhline(0.5, color=INK2, lw=0.9, zorder=1)
for ax in (axL, axR):
    style(ax)
    ax.set_xlabel("Boosting rounds", fontsize=8.5, color=INK2)
style(axS, ygrid=False)
axS.set_yticks([y for y, _ in ylabels], [t for _, t in ylabels])
axS.tick_params(axis="y", colors=INK, labelsize=8.5)
axS.set_ylim(min(y for y, _ in ylabels) - 0.6, 0.6)
axS.grid(axis="x", color=GRID, lw=0.6)
axS.set_xlabel("Boosting rounds", fontsize=8.5, color=INK2)
axL.set_title("LightGBM: loss (lower is better)", loc="left", fontsize=11, color=INK, path_effects=BOLD, pad=22)
axR.set_title("LightGBM: direction AUC (0.5 = guessing)", loc="left", fontsize=11, color=INK, path_effects=BOLD, pad=22)
axS.set_title("Each dot = the round one head (of one seed) finally uses (lowest val1 loss)", loc="left", fontsize=10, color=INK, pad=6)
hd = [Line2D([], [], color=SLOTS[k], lw=2.2, label=lab) for k, (v, lab, _) in enumerate(VARS) if v in runs]
for ax in (axL, axR):
    ax.legend(handles=hd, loc="lower left", fontsize=8.5, frameon=False, labelcolor=INK, handlelength=1.6,
              ncol=len(hd), bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2, columnspacing=1.4)
notes = ["Hollow = old rule: stop after 50 rounds with no new low", "Filled = new rule: stop after 500 rounds with no new low",
         "Each seed has 6 heads (3 horizons x long / short), each picks its own round",
         "Each round adds 1 small tree for each of the 3 classes (up, down, flat)",
         "\"50\" and \"500\" count rounds",
         f"Lines stop at round {x[-1]}: up to here every lookback, seed and head still has trees"]
for i, t in enumerate(notes):
    axT.text(0.02, 0.98 - i * 0.17, t, ha="left", va="top", fontsize=9, color=INK2, transform=axT.transAxes)
fig.suptitle("Step 1 · Lookback: LightGBM learning curve (vs boosting rounds; seed average; train and val1 only)",
             x=0.006, y=1 - 0.2 / H, ha="left", va="top", fontsize=13, color=INK, path_effects=BOLD)
leg = [Line2D([], [], color=INK, lw=1.5, label="Solid = val1"),
       Line2D([], [], color=INK, lw=1.5, dashes=(4, 2.5), label="Dashed = training set (fixed 24,000 samples)"),
       Line2D([], [], color=INK2, lw=0.9, ls=(0, (1, 2)), label="Dotted = loss of guessing (training-set class shares)")]
fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.006, 1 - 0.55 / H), ncol=3, frameon=False,
           fontsize=9, labelcolor=INK2, handlelength=2.2, columnspacing=1.8)
out = HERE / OUTNAME
fig.savefig(out, dpi=150, facecolor="white")
print(out)
