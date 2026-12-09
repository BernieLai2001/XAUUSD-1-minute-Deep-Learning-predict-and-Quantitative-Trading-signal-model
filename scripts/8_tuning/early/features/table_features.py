# 把 summary.json 印成一张 Markdown 表（回复里的数字直接从这里来，不手抄）
import json
from pathlib import Path

S = json.load(open(Path(__file__).resolve().parent / "summary.json"))
B = lambda t: f"**{t}**" if t in ("更好", "更差", "能预测方向") else t
print("| 模型 | 特征 | 主要指标（平均） | 每个种子 | 比现在的设置 | 主要指标判断 | 方向 AUC（95% 区间） | 方向判断 |")
print("|---|---|---|---|---|---|---|---|")
last = None
for r in S["rows"]:
    m = r["model"] if r["model"] != last else ""
    last = r["model"]
    if r["n"] > 1:
        seeds = " / ".join(f"{x:.4f}" for x in r["seeds"])
    else:
        seeds = "1 次（没有随机性）" if r.get("converged") in (None, True) else "1 次（没有随机性；有的头到 1000 步上限没完全收敛）"
    d = "—" if r["is_base"] else f"{r['delta']:+.4f}"
    print(f"| {m} | {r['label']} | {r['mean']:.4f} | {seeds} | {d} | {B(r['rule2'])} | "
          f"{r['dir_auc']:.3f}（{r['dir_lo']:.3f}–{r['dir_hi']:.3f}） | {B(r['rule1'])} |")
if S["missing"]:
    print("还没有结果：", "；".join(S["missing"]))
