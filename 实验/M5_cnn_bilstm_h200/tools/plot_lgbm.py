# LightGBM（4 年数据）learning curve：default 和 best，3 个种子的均值；上：loss，下：方向 AUC → results_lgbm/fig_lgbm_curve.png
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS", "sans-serif"]; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parents[1]; R = HERE / "results_lgbm"
S = json.load(open(R / "summary.json"))
C = {"default": "#257de0", "best": "#f47230"}
fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
for var in ("default", "best"):
    cs = [json.load(open(R / "runs_lgbm" / f"lgbm_{var}" / f"seed{s}.json"))["curve"] for s in (42, 43, 44)]
    k = min(len(c["trees"]) for c in cs); t = cs[0]["trees"][:k]
    m = lambda key: np.mean([c[key][:k] for c in cs], 0)
    ax[0].plot(t, m("val1_loss"), color=C[var], lw=2, label=f"{var}：val1")
    ax[0].plot(t, m("train_loss"), color=C[var], lw=1.5, ls="--", label=f"{var}：训练集")
    ax[1].plot(t, m("val1_dir_auc"), color=C[var], lw=2, label=f"{var}：val1")
    ax[1].plot(t, m("train_dir_auc"), color=C[var], lw=1.5, ls="--", label=f"{var}：训练集")
    for rs in S["rows"][var]["best_rounds"]:
        ax[0].axvline(np.mean(rs), color=C[var], lw=0.8, alpha=0.4)
ax[1].axhline(0.5, color="gray", lw=1, ls=":")
ax[0].set_ylabel("loss（6 个头的交叉熵）"); ax[1].set_ylabel("方向 AUC"); ax[1].set_xlabel("轮数")
ax[0].set_title("LightGBM learning curve（4 年数据，3 个种子平均；细竖线 = 每个种子 6 个头选中轮数的平均）")
for a in ax: a.grid(alpha=0.3); a.legend(fontsize=9, ncol=2)
fig.tight_layout(); fig.savefig(R / "fig_lgbm_curve.png", dpi=150)
