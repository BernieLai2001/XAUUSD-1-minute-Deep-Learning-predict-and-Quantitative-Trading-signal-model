# 补跑后，同一个模型的几种取法训练长度一样（Conv1D、LSTM 6 个 epoch，浅层神经网络 12 个 epoch）。
# 如果都在这么长里面选 val1 loss 最低的那一步（规则和原来一样，只是不在 3 个 epoch 停），主要指标是多少？
#   数字直接从 runs/ 的曲线里取（每 100 步一个点，和原来选步的方法相同）；判断用规则 2（和第 1 步相同）
#   只能算主要指标：方向 AUC 的 95% 区间要用存下来的预测，曲线里没存
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROWS = [("conv1d", "Conv1D", [("60", "60 分钟（现在）"), ("15", "15 分钟"), ("30", "30 分钟")]),
        ("lstm", "单层 LSTM", [("60", "60 分钟（现在）"), ("15", "15 分钟"), ("30", "30 分钟")]),
        ("mlp", "浅层神经网络（4.8）", [("l7", "59 分钟内 7 个点（现在）"), ("cur", "当前 1 分钟"), ("m15", "15 分钟内 5 个点"),
                                   ("all60", "60 分钟全部")])]
print("| 模型 | 用过去哪些分钟 | 原来（最多 3 个 epoch，最低点在最后才加倍） | 原来的判断 | 一样长时最低点在第几个 epoch（3 个种子） "
      "| 一样长时主要指标（平均） | 每个种子 | 比现在的设置 | 一样长时的判断 |")
print("|---|---|---|---|---|---|---|---|---|")
for m, name, vs in ROWS:
    res = {}
    for v, lab in vs:
        d = [json.load(open(HERE / "runs" / f"{m}_{v}" / f"seed{s}.json")) for s in (42, 43, 44)]
        spe = d[0]["steps_per_epoch"]
        best_i = [int(np.argmin(x["curve"]["val1_loss"])) for x in d]
        res[v] = {"orig": np.array([x["check"]["orig_val1_primary"] for x in d]),
                  "new": np.array([x["curve"]["val1_primary"][i] for x, i in zip(d, best_i)]),
                  "ep": [x["curve"]["step"][i] / spe for x, i in zip(d, best_i)], "lab": lab, "len": d[0]["steps"] / spe}
    base = vs[0][0]
    for k, (v, lab) in enumerate(vs):
        r = res[v]
        out = []
        for key in ("orig", "new"):
            bm = res[base][key].mean()
            dl = r[key].mean() - bm
            if v == base:
                out.append(("现在的设置", None))
            elif dl > 0.0010 and (r[key] > bm).all():
                out.append(("**更好**", dl))
            elif dl < -0.0010:
                out.append(("**更差**", dl))
            else:
                out.append(("差不多", dl))
        o, n = out
        print(f"| {name if k == 0 else ''} | {lab} | {r['orig'].mean():.4f}{'' if o[1] is None else f'（{o[1]:+.4f}）'} | {o[0]} "
              f"| {' / '.join(f'{e:.1f}' for e in r['ep'])}（曲线画到第 {r['len']:.0f} 个） | {r['new'].mean():.4f} "
              f"| {' / '.join(f'{x:.4f}' for x in r['new'])} | {'—' if n[1] is None else f'{n[1]:+.4f}'} | {n[0]} |")
