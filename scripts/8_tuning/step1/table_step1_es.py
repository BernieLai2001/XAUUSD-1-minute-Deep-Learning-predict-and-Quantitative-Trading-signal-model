# 第 1 步结果表（新的"训练多久"规则）：把 summary_es.json 印成一张 Markdown 表（回复里的数字直接从这里来，不手抄）
#   和 table_step1.py 相同的列，最后加一列"原来的停法下"（summary.json 里的旧结果），看换了停法以后结论有没有变
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = json.load(open(HERE / "summary_es.json"))
B = lambda t: f"**{t}**" if t in ("更好", "更差", "能预测方向") else t

print("| 模型 | 用过去哪些分钟 | 主要指标（平均） | 每个种子 | 比现在的设置 | 主要指标判断 | 方向 AUC（95% 区间） | 方向判断 | 原来的停法下：主要指标 / 判断 |")
print("|---|---|---|---|---|---|---|---|---|")
last = None
for r in S["rows"]:
    m = r["model"] if r["model"] != last else ""
    last = r["model"]
    if r["n"] > 1:
        seeds = " / ".join(f"{x:.4f}" for x in r["seeds"])
    else:
        t = r["train"][0]
        seeds = "1 次（没有随机性）" if t["converged"] else "1 次（没有随机性；**没有收敛**）"
    d = "—" if r["is_base"] else f"{r['delta']:+.4f}"
    o = r["old"]
    if o is None:
        was = "—"
    else:
        changed = (o["rule2"] != r["rule2"]) or (o["rule1"] != r["rule1"])
        was = f"{o['mean']:.4f} / {o['rule2']}" + ("、能预测方向" if o["rule1"] == "能预测方向" else "") + ("（**结论变了**）" if changed else "")
    print(f"| {m} | {r['short']} | {r['mean']:.4f} | {seeds} | {d} | {B(r['rule2'])} | "
          f"{r['dir_auc']:.3f}（{r['dir_lo']:.3f}–{r['dir_hi']:.3f}） | {B(r['rule1'])} | {was} |")
if S["missing"]:
    print("\n还没有结果：", "；".join(S["missing"]))
