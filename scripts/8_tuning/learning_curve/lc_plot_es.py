# 第 1 步（用过去哪些分钟）的 learning curve，按新的停法（早停 P = 10）——读 es_runs.py 和补跑（lc_runs.py → runs_es_ext）的结果
#   一个模型一行；每行两个子图：左 = loss（越低越好），右 = 方向 AUC（0.5 = 瞎猜）；两个子图各自一个纵轴（不是双轴图）
#   颜色 = 用过去哪些分钟（现在的设置固定用第 1 个颜色）；实线 = val1，虚线 = 训练集（固定抽的 24,000 个样本）；每条线是 3 个种子的平均
#   同一个模型的所有线一样长（停得早的种子补跑到这个模型里最长的那次；补跑的前面那段应和早停那次一模一样，下面核对）
#   loss 子图底部的短竖线 = 每个种子选用的那一步（val1 loss 最低）；顶部的短竖线 = 每个种子按早停规则停下的地方（之后是补跑，只为画图）
#   用法：python lc_plot_es.py [输出文件名]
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
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]       # 参考色板的前 4 个颜色，顺序固定（和 lc_plot.py 相同，已用检查脚本验过）
BOLD = [pe.withStroke(linewidth=0.7, foreground=INK)]
SPE = 905
ROWS = [("conv1d", "Conv1D", [("60", "60 分钟（现在）"), ("15", "15 分钟"), ("30", "30 分钟")]),
        ("lstm", "单层 LSTM", [("60", "60 分钟（现在）"), ("15", "15 分钟"), ("30", "30 分钟")]),
        ("mlp", "浅层神经网络（4.8）", [("l7", "59 分钟内 7 个点（现在）"), ("cur", "当前 1 分钟"), ("m15", "15 分钟内 5 个点"),
                                   ("all60", "60 分钟全部")])]
OUTNAME = sys.argv[1] if len(sys.argv) > 1 else "learning_curves_step1_es.png"

arr, _ = ex.load()
pn = naive_probs(arr["y_train"])


def naive_loss(y):
    lp = np.log(np.broadcast_to(pn, (len(y),) + pn.shape))
    m = y >= 0
    return float(-np.take_along_axis(lp, np.maximum(y, 0)[..., None], -1)[..., 0][m].mean())


NV = naive_loss(arr["y_val1"])
NT = float(np.mean([naive_loss(arr["y_train"][np.sort(np.random.default_rng(s).choice(len(arr["end_train"]), 24000, replace=False))])
                    for s in (42, 43, 44)]))

# 读结果并核对：补跑那次在早停那次记录过的每一步上，所有曲线都应一模一样
worst, n_ext, n_pts, unequal = 0.0, 0, 0, []
rows = []
for m, name, vs in ROWS:
    out = []
    for v, lab in vs:
        d = []
        for s in (42, 43, 44):
            fe = HERE / "runs_es" / f"{m}_{v}" / f"seed{s}.json"
            if not fe.exists():
                break
            e = json.load(open(fe))
            c = e["curve"]
            fx = HERE / "runs_es_ext" / f"{m}_{v}" / f"seed{s}.json"
            if fx.exists():
                x = json.load(open(fx))["curve"]
                k = len(c["step"])
                assert x["step"][:k] == c["step"]
                for key in c:
                    if key != "step":
                        worst = max(worst, float(np.abs(np.array(x[key][:k]) - np.array(c[key])).max()))
                n_ext, n_pts = n_ext + 1, n_pts + k
                c = x
            sel = e["select"]["10"]
            d.append({"curve": c, "best": sel["best_step"], "stop": sel["stop_step"] or e["ran_steps"]})
        out.append((v, lab, d if len(d) == 3 else None))
    lens = {len(x["curve"]["step"]) for _, _, d in out if d for x in d}
    if len(lens) > 1:
        unequal.append(f"{name}：{sorted(lens)}")
    rows.append((m, name, out))
rows = [(m, name, vs) for m, name, vs in rows if any(d for _, _, d in vs)]   # 还没有结果的模型先不画（只在试画时会出现）
print(f"核对：{n_ext} 次补跑、{n_pts} 个和早停那次对得上的记录点，所有曲线最大差 {worst:.2e}；"
      f"同一个模型里长度不一样的：{unequal or '没有'}")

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
    lo_y, hi_y, beyond = [], [], []
    n = min(len(x["curve"]["step"]) for _, _, d in vs if d for x in d)   # 裁到这个模型里停得最早的那次（不补跑）
    for k, (v, lab, d) in enumerate(vs):
        if not d:
            continue
        c = SLOTS[k]
        ep = np.array(d[0]["curve"]["step"][:n]) / SPE
        for key, ls in (("val1", "-"), ("train", "--")):
            loss = np.mean([x["curve"][f"{key}_loss"][:n] for x in d], axis=0)
            auc = np.mean([x["curve"][f"{key}_dir_auc"][:n] for x in d], axis=0)
            axL.plot(ep, loss, ls, color=c, lw=1.5, dashes=(4, 2.5) if ls == "--" else (None, None))
            axR.plot(ep, auc, ls, color=c, lw=1.5, dashes=(4, 2.5) if ls == "--" else (None, None))
            lo_y.append(loss.min())
            hi_y.append(loss[min(2, len(loss) - 1):].max())
        for x in d:                                      # 每个种子选用的那一步（都在停下之前，所以都在图里）
            if x["best"] <= d[0]["curve"]["step"][n - 1]:
                axL.plot([x["best"] / SPE] * 2, [0, 0.045], color=c, lw=1.6, transform=axL.get_xaxis_transform(), solid_capstyle="butt")
            else:                                        # 选中的一步在画图范围之外：在右边写出是第几个 epoch
                beyond.append((lab.replace("（现在）", ""), x["best"] / SPE))
    lo, hi = min(lo_y + [NV, NT]), max(hi_y + [NV, NT])
    pad = 0.08 * (hi - lo)
    axL.set_ylim(lo - 1.6 * pad, hi + 1.6 * pad)
    for yv, t in ((NV, "瞎猜：val1"), (NT, "瞎猜：训练集")):
        axL.axhline(yv, color=INK2, lw=0.9, ls=(0, (1, 2)), zorder=1)
        axL.text(axL.get_xlim()[1], yv, t + f" {yv:.3f}", ha="right", va="bottom", fontsize=8, color=INK2)
    axR.axhline(0.5, color=INK2, lw=0.9, zorder=1)
    if beyond:                                       # 选中的一步在画图范围之外的：在图的右上角写出来
        g = {}
        for lab, e in beyond:
            g.setdefault(lab, []).append(f"{e:.1f}")
        axL.text(1.0, 1.02, "选中的一步在图外（第几个 epoch）：" + "；".join(f"{k} {'、'.join(v)}" for k, v in g.items()),
                 color=INK2, fontsize=8, ha="right", va="bottom", transform=axL.transAxes)
    for ax in (axL, axR):
        style(ax)
        ax.set_xlabel("epoch", fontsize=8.5, color=INK2)
    axL.set_title(f"{name}：loss（越低越好）", loc="left", fontsize=11, color=INK, path_effects=BOLD, pad=22)
    axR.set_title(f"{name}：方向 AUC（0.5 = 瞎猜）", loc="left", fontsize=11, color=INK, path_effects=BOLD, pad=22)
    hd = [Line2D([], [], color=SLOTS[k], lw=2.2, label=lab) for k, (_, lab, d) in enumerate(vs) if d]
    for ax in (axL, axR):                                 # 颜色说明放在标题和图之间，不挡曲线
        ax.legend(handles=hd, loc="lower left", fontsize=8.5, frameon=False, labelcolor=INK, handlelength=1.6,
                  ncol=len(hd), bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2, columnspacing=1.4)
fig.suptitle("第 1 步 · 用过去哪些分钟：learning curve（按早停规则：连续 10 个 epoch 没有新低才停；3 个种子的平均；只用训练集和 val1）",
             x=0.006, y=1 - 0.2 / fig.get_figheight(), ha="left", va="top", fontsize=13, color=INK, path_effects=BOLD)
leg = [Line2D([], [], color=INK, lw=1.5, label="实线 = val1"),
       Line2D([], [], color=INK, lw=1.5, dashes=(4, 2.5), label="虚线 = 训练集（固定抽的 24,000 个样本）"),
       Line2D([], [], color=INK2, lw=0.9, ls=(0, (1, 2)), label="点线 = 瞎猜（按训练集的比例给概率）的 loss"),
       Line2D([], [], color=INK, lw=1.6, marker="|", ls="", ms=8, label="底部短竖线 = 每个种子选用的那一步（val1 loss 最低）"),
       Line2D([], [], ls="", label="每个模型的线都画到它停得最早的那次为止（所以一样长）；选中的一步在这之后的，写在图的右上角"),
       Line2D([], [], ls="", label="1 个 epoch = 把训练集完整过一遍 = 905 步")]
fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.006, 1 - 0.55 / fig.get_figheight()), ncol=3, frameon=False,
           fontsize=9, labelcolor=INK2, handlelength=2.2, columnspacing=1.8)
out = HERE / OUTNAME
fig.savefig(out, dpi=150, facecolor="white")
print(out, "| naive loss val1 %.4f train %.4f" % (NV, NT))
