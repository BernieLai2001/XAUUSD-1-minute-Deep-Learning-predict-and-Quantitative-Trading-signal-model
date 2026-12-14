# CNN-BiLSTM 调参的三张图（读 report_cbl.py 写的 summary.json 和每次训练的 curve）
#   图 1：每个设置的主要指标比默认高多少（3 个种子的点 + 平均），灰带 = ±0.0010（规则 2 的"差不多"范围）
#   图 2：方向 AUC 和按交易日重抽样的 95% 区间，竖线 = 0.5（规则 1）
#   图 3：默认设置 3 个种子的学习曲线（训练集固定 24,000 个样本 vs val1 的 loss），竖线 = 早停选中的那一步
#   用法：python tools/plot_cbl.py [结果文件夹，默认 results_h200]
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results_h200"
S = json.load(open(RES / "summary.json"))
rows, base = S["rows"], S["base_mean"]
plt.rcParams.update({"font.family": ["PingFang SC", "Heiti TC", "Arial Unicode MS", "sans-serif"], "font.size": 10,
                     "axes.edgecolor": "#d9d9d9", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#ececec"
STEPN = {"s0": "默认", "s1": "1 回看", "s2": "2 特征", "s3": "3 结构", "s4": "4 学习率", "s5": "5 批量",
         "s6": "6 防过拟合", "s7": "7 数据量", "s8": "8 加大参数"}
NAME = {"default": "默认（L60, C32, U64）", "L15": "回看 15 分钟", "L30": "回看 30 分钟",
        "drop_price_change": "去掉价格变化", "drop_trend": "去掉趋势", "drop_momentum": "去掉动量",
        "drop_volatility": "去掉波动", "drop_order_flow": "去掉订单流", "drop_liquidity": "去掉流动性",
        "drop_time": "去掉时间", "drop_macro": "去掉宏观", "long7": "加 7 个长历史特征",
        "c16": "卷积核 16", "c64": "卷积核 64", "k3": "卷积宽 3", "conv1": "卷积 1 层", "u32": "BiLSTM 32",
        "u128": "BiLSTM 128", "d32": "Dense 32", "lr3e-4": "学习率 3e-4", "lr3e-3": "学习率 3e-3",
        "b128": "批量 128", "b512": "批量 512", "l2_0": "不用 L2", "l2_0.01": "L2 0.01", "do0": "dropout 0",
        "do0.5": "dropout 0.5", "gn0.1": "输入噪声 0.1", "r25": "只用最近 25%", "r50": "只用最近 50%",
        "r75": "只用最近 75%", "u256": "BiLSTM 256", "u512": "BiLSTM 512", "u1024": "BiLSTM 1024",
        "c64u512d256": "C64 U512 D256", "c128n3u768d256": "C128×3 U768 D256", "c128n3u1024d128": "C128×3 U1024 D128"}
ORDER = list(NAME)
rows = sorted(rows, key=lambda r: (r["step"], ORDER.index(r["var"])))
labels = [f"{STEPN[r['step']]} · {NAME[r['var']]}" for r in rows]
ys = list(range(len(rows)))[::-1]


def frame(ax):
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=9, color=INK)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    prev = None
    for y, r in zip(ys, rows):                      # 每一步之间一条细线
        if prev and r["step"] != prev:
            ax.axhline(y + 0.5, color="#d9d9d9", lw=1)
        prev = r["step"]


# 图 1：主要指标比默认
fig, ax = plt.subplots(figsize=(8, 10.5))
frame(ax)
ax.axvspan(-0.0010, 0.0010, color="#efefef", zorder=0)
ax.axvline(0, color="#9c9c9c", lw=1)
for y, r in zip(ys, rows):
    d = [s - base for s in r["seeds"]]
    ax.scatter(d, [y] * 3, s=22, color=BLUE, alpha=0.45, edgecolor="white", lw=1, zorder=3)
    ax.scatter([r["delta"]], [y], s=60, color=BLUE, edgecolor="white", lw=2, zorder=4)
    if r["rule2"] in ("更差", "更好"):
        ax.text(max(d) + 0.0004, y, f"{r['rule2']} {r['delta']:+.4f}", va="center", fontsize=8.5, color=INK)
ax.set_xlabel(f"主要指标 − 默认的均值（{base:.4f}）", color=INK)
ax.set_title("每个设置的主要指标（val1）：大点 = 3 个种子的平均，小点 = 每个种子\n灰带 = ±0.0010，规则 2 下算\"差不多\"；没有一个设置\"更好\"",
             loc="left", fontsize=11, color=INK)
fig.tight_layout()
fig.savefig(RES / "fig1_primary.png", dpi=160)

# 图 2：方向 AUC
fig, ax = plt.subplots(figsize=(8, 10.5))
frame(ax)
ax.axvline(0.5, color="#9c9c9c", lw=1)
for y, r in zip(ys, rows):
    ax.plot([r["dir_lo"], r["dir_hi"]], [y, y], color=BLUE, lw=2, solid_capstyle="round", zorder=3)
    ax.scatter([r["dir_auc"]], [y], s=50, color=BLUE, edgecolor="white", lw=2, zorder=4)
    if not r["rule1"]:
        ax.text(r["dir_hi"] + 0.001, y, "区间包含 0.5", va="center", fontsize=8.5, color=INK)
ax.set_xlabel("方向 AUC（6 个头平均，3 个种子平均）", color=INK)
ax.set_title(f"方向 AUC 和 95% 区间（val1 的 {S['n_days']} 个交易日重抽样 {S['B']} 次）\n除\"只用最近 25%\"外，区间下限都高于 0.5，但都只比 0.5 高 0.01 左右",
             loc="left", fontsize=11, color=INK)
fig.tight_layout()
fig.savefig(RES / "fig2_direction_auc.png", dpi=160)

# 图 3：默认设置的学习曲线
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, s in zip(axs, (42, 43, 44)):
    r = json.load(open(RES / "runs" / "s0_default" / f"seed{s}.json"))
    c, spe = r["curve"], r["steps_per_epoch"]
    ep = [x / spe for x in c["step"]]
    ax.plot(ep, c["train_loss"], color=BLUE, lw=1.5, label="训练集（固定 24,000 个样本）")
    ax.plot(ep, c["val1_loss"], color=ORANGE, lw=1.5, label="val1")
    b = r["select"]["10"]["best_step"] / spe
    ax.axvline(b, color="#9c9c9c", lw=1)
    ax.text(b, 0.45, f" 选中第 {b:.1f} 个 epoch", fontsize=8.5, color=INK2, va="center", transform=ax.get_xaxis_transform())
    ax.set_title(f"种子 {s}", loc="left", fontsize=10, color=INK)
    ax.set_xlabel("epoch", color=INK)
    ax.grid(color=GRID, lw=1)
    ax.set_axisbelow(True)
axs[0].set_ylabel("loss（6 个头平均的交叉熵）", color=INK)
fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper right", ncol=2)
fig.suptitle("默认设置的学习曲线：训练集 loss 一直下降，val1 loss 很早就不再下降", x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout()
fig.savefig(RES / "fig3_learning_curve.png", dpi=160)
print("saved", RES)
