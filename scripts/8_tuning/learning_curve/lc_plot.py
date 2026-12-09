# 画"往回看多久"测试的 learning curve（读 lc_runs.py 的结果）
#   一个模型一行；每行两个子图：左 = loss（越低越好），右 = 方向 AUC（0.5 = 瞎猜）
#   颜色 = 用过去哪些分钟（现在的设置固定用第 1 个颜色）；实线 = val1，虚线 = 训练集（固定抽的 24,000 个样本）
#   每条线是 3 个种子的平均；loss 子图底部的短竖线 = 每个种子最后选用的那一步（val1 loss 最低）
#   灰色点线 = 瞎猜（按训练集的比例给概率）的 loss；两个子图各自一个纵轴（不是双轴图）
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
from matplotlib.ticker import MaxNLocator

plt.rcParams.update({"font.family": ["Hiragino Sans GB", "Arial Unicode MS"], "axes.unicode_minus": False})
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT / "src"))
from gold_dl import experiment as ex
from gold_dl.evaluation import naive_probs

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]       # 参考色板的前 4 个颜色，顺序固定
BOLD = [pe.withStroke(linewidth=0.7, foreground=INK)]
ROWS = [("conv1d", "Conv1D", [("60", "60 分钟（现在）"), ("15", "15 分钟"), ("30", "30 分钟")]),
        ("lstm", "单层 LSTM", [("60", "60 分钟（现在）"), ("15", "15 分钟"), ("30", "30 分钟")]),
        ("mlp", "浅层神经网络（4.8）", [("l7", "59 分钟内 7 个点（现在）"), ("cur", "当前 1 分钟"), ("m15", "15 分钟内 5 个点"),
                                   ("all60", "60 分钟全部")]),
        ("bilstm", "双向 LSTM", [("60", "60 分钟（现在）"), ("15", "15 分钟"), ("30", "30 分钟")]),
        ("transformer", "小型 Transformer", [("60", "60 分钟（现在）"), ("15", "15 分钟"), ("30", "30 分钟")])]

# 用法：python lc_plot.py [模型,模型,...] [输出文件名] [标题]；不给就画全部
KEEP = sys.argv[1].split(",") if len(sys.argv) > 1 else [m for m, _, _ in ROWS]
ROWS = [r for r in ROWS if r[0] in KEEP]
OUTNAME = sys.argv[2] if len(sys.argv) > 2 else "learning_curves.png"
TITLE = sys.argv[3] if len(sys.argv) > 3 else "“往回看多久”测试的 learning curve（3 个种子的平均；只用训练集和 val1）"

# 瞎猜的 loss：val1 一个数；训练集 3 个种子各抽 24,000 个样本，取平均
arr, _ = ex.load()
pn = naive_probs(arr["y_train"])


def naive_loss(y):
    lp = np.log(np.broadcast_to(pn, (len(y),) + pn.shape))
    m = y >= 0
    return float(-np.take_along_axis(lp, np.maximum(y, 0)[..., None], -1)[..., 0][m].mean())


NV = naive_loss(arr["y_val1"])
NT = float(np.mean([naive_loss(arr["y_train"][np.sort(np.random.default_rng(s).choice(len(arr["end_train"]), 24000, replace=False))])
                    for s in (42, 43, 44)]))


def load(m, v):
    rs = [HERE / "runs" / f"{m}_{v}" / f"seed{s}.json" for s in (42, 43, 44)]
    return [json.load(open(f)) for f in rs] if all(f.exists() for f in rs) else None


rows = [(m, name, [(v, lab, load(m, v)) for v, lab in vs]) for m, name, vs in ROWS]
rows = [(m, name, vs) for m, name, vs in rows if any(d for _, _, d in vs)]

# 核对（按步数对齐）：重跑的曲线在原来那次记录过的每一步上应和原来一模一样；原来选中的那一步和主要指标也应一样
sys.path.insert(0, str(HERE))
import lc_runs as LC
worst = {"val1": 0.0, "train": 0.0}
n_runs, n_pts, bad = 0, 0, []
for m, _, vs in rows:
    for v, _, d in vs:
        for x in d or []:
            o = json.load(open(f"{LC.orig_stem(m, v, x['seed'])}.json"))
            ns, os_ = x["curve"]["step"], o["curve"]["step"]
            common = [s for s in os_ if s in ns]
            n_runs, n_pts = n_runs + 1, n_pts + len(common)
            for k, ok in (("val1", "val1"), ("train", "train_eval")):
                if ok in o["curve"]:
                    dd = max(abs(x["curve"][f"{k}_loss"][ns.index(s)] - o["curve"][ok][os_.index(s)]) for s in common)
                    worst[k] = max(worst[k], dd)
            inside = [s for s in common if s <= o["steps"]]
            best = min(inside, key=lambda s: x["curve"]["val1_loss"][ns.index(s)])
            if best != o["best_step"] or abs(x["curve"]["val1_primary"][ns.index(best)] - o["val1_primary"]) > 1e-12:
                bad.append((m, v, x["seed"]))
print(f"核对：{n_runs} 次重跑、{n_pts} 个对得上的记录点；val1 loss 最大差 {worst['val1']:.2e}，训练集 loss 最大差 {worst['train']:.2e}"
      f"（只有 60 分钟的原记录里有训练集曲线）；选中那一步或主要指标对不上的：{bad or '没有'}")
fig, axes = plt.subplots(len(rows), 2, figsize=(14, 3.4 * len(rows) + 1.6), dpi=150, squeeze=False,
                         gridspec_kw={"wspace": 0.16, "hspace": 0.62, "left": 0.06, "right": 0.985,
                                      "top": 1 - 1.55 / (3.4 * len(rows) + 1.6), "bottom": 0.45 / (3.4 * len(rows) + 1.6)})


def style(ax):
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color(AXIS)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=8.5, length=0, pad=4)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


for r, (m, name, vs) in enumerate(rows):
    axL, axR = axes[r]
    lo_y, hi_y = [], []
    for k, (v, lab, d) in enumerate(vs):
        if not d:
            continue
        c = SLOTS[k]
        ep = np.array(d[0]["curve"]["step"]) / d[0]["steps_per_epoch"]
        for key, ls in (("val1", "-"), ("train", "--")):
            loss = np.mean([x["curve"][f"{key}_loss"] for x in d], axis=0)
            auc = np.mean([x["curve"][f"{key}_dir_auc"] for x in d], axis=0)
            axL.plot(ep, loss, ls, color=c, lw=1.5, dashes=(4, 2.5) if ls == "--" else (None, None))
            axR.plot(ep, auc, ls, color=c, lw=1.5, dashes=(4, 2.5) if ls == "--" else (None, None))
            lo_y.append(loss.min())
            hi_y.append(loss[min(2, len(loss) - 1):].max())
        for x in d:                                      # 每个种子最后选用的那一步
            axL.plot([x["check"]["orig_best_step"] / x["steps_per_epoch"]] * 2, [0, 0.045], color=c, lw=1.6,
                     transform=axL.get_xaxis_transform(), solid_capstyle="butt")
    lo, hi = min(lo_y + [NV, NT]), max(hi_y + [NV, NT])
    pad = 0.08 * (hi - lo)
    axL.set_ylim(lo - 1.6 * pad, hi + pad)
    for yv, t in ((NV, "瞎猜：val1"), (NT, "瞎猜：训练集")):
        axL.axhline(yv, color=INK2, lw=0.9, ls=(0, (1, 2)), zorder=1)
        axL.text(axL.get_xlim()[1], yv, t + f" {yv:.3f}", ha="right", va="bottom", fontsize=8, color=INK2)
    axR.axhline(0.5, color=INK2, lw=0.9, zorder=1)
    for ax in (axL, axR):
        style(ax)
        ax.set_xlabel("epoch", fontsize=8.5, color=INK2)
    axL.set_title(f"{name}：loss（越低越好）", loc="left", fontsize=11, color=INK, path_effects=BOLD, pad=22)
    axR.set_title(f"{name}：方向 AUC（0.5 = 瞎猜）", loc="left", fontsize=11, color=INK, path_effects=BOLD, pad=22)
    hd = [Line2D([], [], color=SLOTS[k], lw=2.2, label=lab) for k, (_, lab, d) in enumerate(vs) if d]
    for ax in (axL, axR):                                 # 颜色说明放在标题和图之间，不挡曲线
        ax.legend(handles=hd, loc="lower left", fontsize=8.5, frameon=False, labelcolor=INK, handlelength=1.6,
                  ncol=len(hd), bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2, columnspacing=1.4)
fig.suptitle(TITLE, x=0.006, y=1 - 0.2 / fig.get_figheight(),
             ha="left", va="top", fontsize=13, color=INK, path_effects=BOLD)
leg = [Line2D([], [], color=INK, lw=1.5, label="实线 = val1"),
       Line2D([], [], color=INK, lw=1.5, dashes=(4, 2.5), label="虚线 = 训练集（固定抽的 24,000 个样本）"),
       Line2D([], [], color=INK2, lw=0.9, ls=(0, (1, 2)), label="点线 = 瞎猜（按训练集的比例给概率）的 loss"),
       Line2D([], [], color=INK, lw=1.6, marker="|", ls="", ms=8, label="底部短竖线 = 原来训练时每个种子选用的那一步（原来那段长度里 val1 loss 最低）"),
       Line2D([], [], ls="", label="1 个 epoch = 把训练集完整过一遍 = 905 步")]
fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.006, 1 - 0.55 / fig.get_figheight()), ncol=3, frameon=False,
           fontsize=9, labelcolor=INK2, handlelength=2.2, columnspacing=1.8)
out = HERE / OUTNAME
fig.savefig(out, dpi=150, facecolor="white")
print(out, "| naive loss val1 %.4f train %.4f" % (NV, NT))
