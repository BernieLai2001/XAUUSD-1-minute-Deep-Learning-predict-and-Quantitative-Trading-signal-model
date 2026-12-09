# LightGBM：原来的停法（连续 50 轮没有新低就停）和新停法（连续 500 轮）对照（读 lgbm_lc.py 的结果；数字不手抄）
#   每种取法 3 个种子 × 6 个头 = 18 个头；每个头各自选 val1 loss 最低的那一轮
#   "50 轮的结果和原来一样吗" = 同一次训练里按 50 轮规则重放出来的预测，和原来那次 LightGBM（lookback/runs）的预测差多少
#   主要指标的差用规则 2 判断（+0.0010 以上并且 3 个种子都高于 50 轮的均值 = 更好；低 0.0010 以上 = 更差；其他 = 差不多）
#   用法：python lgbm_readout.py
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VARS = [("l7", "59 分钟内 7 个点（现在）"), ("cur", "当前 1 分钟"), ("m15", "15 分钟内 5 个点")]
print("| 用过去哪些分钟 | 每个头选中的轮数：原来 50 轮规则（18 个头：最少–最多，中间值） | 新 500 轮规则 | 选中的轮数变了的头 "
      "| 每个头一共训练了多少轮（500 轮规则） | 主要指标：50 轮 → 500 轮（3 个种子平均） | 判断 | 50 轮的结果和原来那次一样吗 |")
print("|---|---|---|---|---|---|---|---|")
for v, lab in VARS:
    fs = [HERE / "runs_lgbm_full" / f"lgbm_{v}" / f"seed{s}.json" for s in (42, 43, 44)]
    if not all(f.exists() for f in fs):
        print(f"| {lab} | 还没跑完 | | | | | | |")
        continue
    rs = [json.load(open(f)) for f in fs]
    hs = [h for r in rs for h in r["heads"]]
    b50, b500, tr = (np.array([h[k] for h in hs]) for k in ("best_50", "best_500", "trained"))
    p50, p500 = np.array([r["val1_primary_50"] for r in rs]), np.array([r["val1_primary_500"] for r in rs])
    d = p500.mean() - p50.mean()
    verdict = "更好" if d > 0.0010 and (p500 > p50.mean()).all() else "更差" if d < -0.0010 else "差不多"
    same = max(r["max_abs_diff_50_vs_old_logits"] for r in rs)
    prim_diff = max(abs(r["val1_primary_50"] - r["old_val1_primary"]) for r in rs)
    caps = sum(h["hit_cap"] for h in hs)
    rng = lambda a: f"{a.min()}–{a.max()}，中间值 {int(np.median(a))}"
    print(f"| {lab} | {rng(b50)} | {rng(b500)} | {int((b500 != b50).sum())} / {len(hs)} | {rng(tr)}{f'（{caps} 个到了上限）' if caps else ''} "
          f"| {p50.mean():.4f} → {p500.mean():.4f}（{d:+.4f}） | {verdict} "
          f"| {'一模一样' if same == 0 else f'预测最大差 {same:.1e}，主要指标最大差 {prim_diff:.1e}'} |")
