# 第 1 步 learning curve 读数（早停 P = 10；数字直接从 runs_es / runs_es_ext 的记录算，不手抄）
#   选中 = val1 loss 最低的那一步；停下 = 连续 10 个 epoch 没有新低的那一步（早停那次曲线的最后一步）
#   "选中 → 停下" = 这 10 个 epoch 里 loss 变了多少（3 个种子的平均）：负 = 还在降，正 = 回升
#   "停下之后有没有更低的 val1 loss" = 补跑的那一段（停下之后，到这个模型最长那次的长度）里，val1 loss 有没有比选中那一步更低
#     有 = 这条早停规则停早了；这个模型里跑得最长的那次没有补跑（它停下的地方就是画图的终点）
#   用法：python lc_readout_es.py
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPE = 905
_src = open(HERE / "lc_plot_es.py").read()              # 行的顺序和名字直接从 lc_plot_es.py 里取（不导入它，免得顺便画图）
_g = {}
exec(_src[_src.index("ROWS = ["):_src.index("\n", _src.index("(\"all60\", \"60 分钟全部\")])]")) + 1], _g)
ROWS = _g["ROWS"]

print("| 模型 | 用过去哪些分钟 | 选中第几个 epoch（3 个种子） | 停在第几个 epoch（3 个种子） | 选中 → 停下：训练集 loss | 选中 → 停下：val1 loss "
      "| 方向 AUC（选中那一步）训练集 / val1 | 方向 AUC（停下那一步）训练集 / val1 | 停下之后有没有更低的 val1 loss |")
print("|---|---|---|---|---|---|---|---|---|")
word = lambda z: "还在降" if z < 0 else "回升"
for m, name, vs in ROWS:
    first = True
    for v, lab in vs:
        fs = [HERE / "runs_es" / f"{m}_{v}" / f"seed{s}.json" for s in (42, 43, 44)]
        if not all(f.exists() for f in fs):
            print(f"| {name if first else ''} | {lab} | 还没跑完 | | | | | | |")
            first = False
            continue
        bs, ss, dtr, dv, a_tr, a_v, e_tr, e_v, later = [], [], [], [], [], [], [], [], []
        for f in fs:
            e = json.load(open(f))
            c, sel = e["curve"], e["select"]["10"]
            i = c["step"].index(sel["best_step"])
            bs.append(sel["best_step"] / SPE)
            ss.append((sel["stop_step"] or e["ran_steps"]) / SPE)
            dtr.append(c["train_loss"][-1] - c["train_loss"][i])
            dv.append(c["val1_loss"][-1] - c["val1_loss"][i])
            a_tr.append(c["train_dir_auc"][i]); a_v.append(c["val1_dir_auc"][i])
            e_tr.append(c["train_dir_auc"][-1]); e_v.append(c["val1_dir_auc"][-1])
            fx = HERE / "runs_es_ext" / f"{m}_{v}" / f"seed{e['seed']}.json"
            if not fx.exists():
                later.append(None)                          # 没有补跑（这个模型里最长的那次，或补跑还没完）
                continue
            x = json.load(open(fx))["curve"]
            k = len(c["step"])
            tail = np.array(x["val1_loss"][k:])
            j = int(np.argmin(tail)) if len(tail) else None
            later.append((x["step"][k + j] / SPE, float(tail[j] - c["val1_loss"][i])) if j is not None and tail[j] < c["val1_loss"][i] else False)
        n_ext = sum(z is not None for z in later)
        lower = [(s, z) for s, z in zip((42, 43, 44), later) if z]
        if n_ext == 0:
            lt = "（没有补跑）"
        elif not lower:
            lt = f"没有（补跑的 {n_ext} 个种子都没有）"
        else:
            lt = "有：" + "；".join(f"种子 {s} 在第 {z[0]:.1f} 个 epoch 低 {-z[1]:.4f}" for s, z in lower)
        print(f"| {name if first else ''} | {lab} | {' / '.join(f'{b:.1f}' for b in bs)} | {' / '.join(f'{s:.1f}' for s in ss)} "
              f"| {np.mean(dtr):+.4f}（{word(np.mean(dtr))}） | {np.mean(dv):+.4f}（{word(np.mean(dv))}） "
              f"| {np.mean(a_tr):.3f} / {np.mean(a_v):.3f} | {np.mean(e_tr):.3f} / {np.mean(e_v):.3f} | {lt} |")
        first = False
