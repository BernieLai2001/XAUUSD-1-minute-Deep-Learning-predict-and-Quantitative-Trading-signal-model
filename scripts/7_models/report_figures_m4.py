# M4 报告用的两张紧凑图（中英文各一套），放在 results/m4/figures/{中文,English}/ 下，文件名以 report_ 开头
#   python scripts/7_models/report_figures_m4.py      （处理环境；先运行 run_baseline.py、error_analysis_m4.py）
# 图 1：(a) 过拟合一小批的损失曲线；(b)(c) Conv1D、单层 LSTM 加与不加 dropout 的训练 / 验证集前一半损失（3 个种子的平均，阴影为最小到最大）
# 图 2：单层 LSTM + dropout 0.2 的代表性错误样本（样本来自 error_analysis_m4.py 选出的 4 个，见 error_examples_lstm_do02.csv）
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gold_dl.config import CFG, path
from gold_dl.plotting import BASE_STYLE, BLUE, FONT, INK, INK2, ORANGE

R = path("results", "m4")
plt.rcParams.update(BASE_STYLE)
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 6.5, "axes.unicode_minus": False})
TX = {"zh": {"dir": "中文", "a": "(a) 过拟合一小批（16 个样本）", "b": "(b) Conv1D", "c": "(c) 单层 LSTM", "step": "训练步数",
             "ep": "epoch", "loss": "交叉熵", "tr": "训练集", "v1": "验证集前一半", "nod": "不加 dropout", "do": "dropout 0.2",
             "f1": "report_图1_训练曲线.png", "f2": "report_图2_代表性错误样本.png",
             "t": {"A": "A 把止损当止盈", "B": "B 把止盈当止损", "C1": "C 漏掉到期（预测止盈）", "ok": "对照：预测止盈且正确"},
             "x": "相对入场的分钟", "y": "价格（美元/盎司）", "mid": "中间价", "band": "持有期内买价高低", "tp": "止盈线", "sl": "止损线",
             "ent": "入场价（卖价）", "cls": {"tp": "止盈", "sl": "止损", "timeout": "到期"},
             "lab": "预测 止盈 {:.2f} / 止损 {:.2f} / 到期 {:.2f}；真实：{}，第 {} 分钟平仓"},
      "en": {"dir": "English", "a": "(a) Overfitting one batch (16 samples)", "b": "(b) Conv1D", "c": "(c) LSTM", "step": "Training step",
             "ep": "Epoch", "loss": "Cross-entropy", "tr": "Training", "v1": "Validation, first half", "nod": "no dropout", "do": "dropout 0.2",
             "f1": "report_fig1_training_curves.png", "f2": "report_fig2_error_examples.png",
             "t": {"A": "A: SL predicted as TP", "B": "B: TP predicted as SL", "C1": "C: missed timeout (predicted TP)", "ok": "Contrast: TP, correct"},
             "x": "Minutes from entry", "y": "Price (USD/oz)", "mid": "Mid price", "band": "Bid high-low while holding", "tp": "Take-profit",
             "sl": "Stop-loss", "ent": "Entry (ask)", "cls": {"tp": "TP", "sl": "SL", "timeout": "timeout"},
             "lab": "pred TP {:.2f} / SL {:.2f} / TO {:.2f}; true: {}, exit at minute {}"}}


def curves(m):
    hs = [json.load(open(p)) for p in sorted((R / m).glob("seed*/history.json"))]
    n = min(len(h["loss"]) for h in hs)
    tr = np.array([h["loss"][:n] for h in hs])
    va = np.array([h["val_loss"][:n] for h in hs])
    return np.arange(1, n + 1), tr, va


# 代表性错误样本需要的数据
HF = CFG["report"]["focus_holding_min"]
ex = pd.read_csv(R / "tables" / "error_examples_lstm_do02.csv")
q = pd.read_parquet(path("processed", "GC_quote_1min.parquet"), columns=["bid_high", "bid_low", "bid_close", "ask_close"])
q = q.reindex(pd.date_range(q.index.min(), q.index.max(), freq="min"))
lab = pd.read_parquet(path("labels", "labels_default.parquet"), columns=["entry_ask"])
arr = np.load(path("model_arrays"), allow_pickle=False)
TO = np.load(path("model_data", "trade_outcomes.npz"), allow_pickle=False)
jf = list(TO["head_names"]).index(f"long_H{HF}")
rowof = pd.Index(arr["time_ns"])

for lang, tx in TX.items():
    out = R / "figures" / tx["dir"]
    plt.rcParams["font.family"] = FONT[lang]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.45))
    for m, col in [("conv1d", BLUE), ("lstm", ORANGE)]:
        c = json.load(open(R / m / "overfit_check.json"))["loss_curve"]
        ax[0].plot(np.arange(1, len(c) + 1), c, color=col, lw=1.2, label={"conv1d": "Conv1D", "lstm": "LSTM"}[m])
    ax[0].set_yscale("log"); ax[0].set_yticks([1, 0.3, 0.1, 0.04]); ax[0].set_yticklabels(["1", "0.3", "0.1", "0.04"])
    ax[0].minorticks_off(); ax[0].set_xlabel(tx["step"]); ax[0].set_ylabel(tx["loss"]); ax[0].legend()
    ax[0].set_title(tx["a"], loc="left", color=INK)
    for a, base, title in [(ax[1], "conv1d", tx["b"]), (ax[2], "lstm", tx["c"])]:
        for m, ls, nm in [(base, "-", tx["nod"]), (base + "_do02", "--", tx["do"])]:
            ep, tr, va = curves(m)
            a.plot(ep, tr.mean(0), color=BLUE, ls=ls, lw=1.2, label=f"{tx['tr']}，{nm}" if lang == "zh" else f"{tx['tr']}, {nm}")
            a.plot(ep, va.mean(0), color=ORANGE, ls=ls, lw=1.2, label=f"{tx['v1']}，{nm}" if lang == "zh" else f"{tx['v1']}, {nm}")
            a.fill_between(ep, va.min(0), va.max(0), color=ORANGE, alpha=0.15, lw=0)
        a.set_xlabel(tx["ep"]); a.set_title(title, loc="left", color=INK)
    h_, l_ = ax[2].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(pad=0.4, rect=(0, 0.08, 1, 1)); fig.savefig(out / tx["f1"], dpi=300); plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.3), sharex=True)
    for a, (_, r) in zip(axes.ravel(), ex.iterrows()):
        t0 = pd.Timestamp(r.time_bj)
        e = t0 + pd.Timedelta(minutes=1)
        w = q.loc[t0 - pd.Timedelta(minutes=59): e + pd.Timedelta(minutes=HF - 1)]
        x = (w.index - e) / pd.Timedelta(minutes=1)
        a.plot(x, (w.bid_close + w.ask_close) / 2, color=INK2, lw=0.9, label=tx["mid"])
        h = x >= 0
        a.fill_between(x[h], w.bid_low[h], w.bid_high[h], color=BLUE, alpha=0.2, lw=0, label=tx["band"])
        ent = lab.entry_ask.loc[t0]
        dd = TO["r_unit"][rowof.get_loc(t0.value), jf]
        a.axhline(ent, color=INK, lw=0.6, ls=":", label=tx["ent"])
        a.axhline(ent + dd, color="#2f9e6b", lw=0.9, ls="--", label=tx["tp"])
        a.axhline(ent - dd, color="#d1495b", lw=0.9, ls="--", label=tx["sl"])
        a.axvline(0, color=INK2, lw=0.5)
        a.axvline(r.exit_min - 1, color=ORANGE, lw=0.8)
        a.set_title(f"{tx['t'][r.type]}（{t0:%m-%d %H:%M} 北京）" if lang == "zh" else f"{tx['t'][r.type]} ({t0:%m-%d %H:%M} Beijing)",
                    loc="left", color=INK)
        a.text(0.01, 0.03, tx["lab"].format(r.p_tp, r.p_sl, r.p_to, tx["cls"][r.true], int(r.exit_min)), transform=a.transAxes,
               fontsize=6.5, color=INK)
    for a in axes[1]:
        a.set_xlabel(tx["x"])
    for a in axes[:, 0]:
        a.set_ylabel(tx["y"])
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=6, frameon=False, fontsize=6.5)
    fig.tight_layout(pad=0.4, rect=(0, 0.05, 1, 1)); fig.savefig(out / tx["f2"], dpi=300); plt.close(fig)
print("done")
