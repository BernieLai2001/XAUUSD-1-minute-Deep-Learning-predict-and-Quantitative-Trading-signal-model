# 把 learning curve 读成一张数字表（3 个种子的平均；数字直接从 runs/ 里的记录算，不手抄）
#   选中的一步 = 原来训练时 val1 loss 最低的那一步（重跑和原来一模一样，见 lc_plot.py 的核对）
#   "之后再训练" = 从选中的那一步到曲线最后一步（3 个种子都跑到原来用过的最多步数），loss 变了多少：负 = 还在降，正 = 回升
#   用法：python lc_readout.py [模型,模型,...]
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_src = open(HERE / "lc_plot.py").read()                 # 行的顺序和名字直接从 lc_plot.py 里取（不导入它，免得顺便画图）
_g = {}
exec(_src[_src.index("ROWS = ["):_src.index("\n\n", _src.index("ROWS = ["))], _g)
ROWS = _g["ROWS"]

keep = sys.argv[1].split(",") if len(sys.argv) > 1 else None
print("| 模型 | 用过去哪些分钟 | 选中的一步在第几个 epoch（3 个种子） | 曲线最后一步 | 之后再训练：训练集 loss | 之后再训练：val1 loss "
      "| 方向 AUC（选中那一步）训练集 / val1 | 方向 AUC（最后一步）训练集 / val1 |")
print("|---|---|---|---|---|---|---|---|")
for m, name, vs in ROWS:
    if keep and m not in keep:
        continue
    first = True
    for v, lab in vs:
        fs = [HERE / "runs" / f"{m}_{v}" / f"seed{s}.json" for s in (42, 43, 44)]
        if not all(f.exists() for f in fs):
            print(f"| {name if first else ''} | {lab} | 还没跑完 | | | | | |")
            first = False
            continue
        d = [json.load(open(f)) for f in fs]
        spe = d[0]["steps_per_epoch"]
        ep, dtr, dv, a_tr, a_v, e_tr, e_v = [], [], [], [], [], [], []
        for x in d:
            c, b = x["curve"], x["check"]["orig_best_step"]
            i = c["step"].index(b)
            ep.append(b / spe)
            dtr.append(c["train_loss"][-1] - c["train_loss"][i])
            dv.append(c["val1_loss"][-1] - c["val1_loss"][i])
            a_tr.append(c["train_dir_auc"][i]); a_v.append(c["val1_dir_auc"][i])
            e_tr.append(c["train_dir_auc"][-1]); e_v.append(c["val1_dir_auc"][-1])
        last = d[0]["curve"]["step"][-1] / spe
        word = lambda z: "还在降" if z < 0 else "回升"
        print(f"| {name if first else ''} | {lab} | {' / '.join(f'{e:.1f}' for e in ep)} | 第 {last:.1f} 个 epoch "
              f"| {np.mean(dtr):+.4f}（{word(np.mean(dtr))}） | {np.mean(dv):+.4f}（{word(np.mean(dv))}） "
              f"| {np.mean(a_tr):.3f} / {np.mean(a_v):.3f} | {np.mean(e_tr):.3f} / {np.mean(e_v):.3f} |")
        first = False
