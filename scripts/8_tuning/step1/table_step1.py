# 第 1 步结果表：把 summary.json（lookback/summary.json 里截图上的 5 个模型）印成一张 Markdown 表（回复里的数字直接从这里来，不手抄）
#   和 lookback/table.py 相同，只是第 2 列用短写法（和默认参数表一致）；另外给逻辑回归注明有没有收敛（从训练记录里读）
from pathlib import Path as _Path  # 仓库里的相对位置（调参时这里写的是本机临时文件夹的绝对路径）
_TUNE = _Path(__file__).resolve().parents[1]   # scripts/8_tuning
_ROOT = _TUNE.parents[1]   # 项目根目录
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = Path(str(_TUNE / "early" / "lookback/runs"))
M4 = Path(str(_ROOT / "results/m4/runs.jsonl"))
S = json.load(open(HERE / "summary.json"))
B = lambda t: f"**{t}**" if t in ("更好", "更差", "能预测方向") else t


def lr_heads(short):
    if short.startswith("59"):                     # 7 个时间点 = M4 最终结果，收敛信息在 M4 的记录里
        r = [json.loads(l) for l in open(M4) if '"model": "logreg"' in l and '"stage": "final"' in l][0]
    else:
        r = json.load(open(OLD / ("logregL1_cur" if short.startswith("当前") else "logregL1_m15") / "seed0.json"))
    return [h["converged"] for h in r["heads"]]


print("| 模型 | 用过去哪些分钟 | 主要指标（平均） | 每个种子 | 比现在的设置 | 主要指标判断 | 方向 AUC（95% 区间） | 方向判断 |")
print("|---|---|---|---|---|---|---|---|")
last = None
for r in S["rows"]:
    m = r["model"] if r["model"] != last else ""
    last = r["model"]
    if r["n"] > 1:
        seeds = " / ".join(f"{x:.4f}" for x in r["seeds"])
    else:
        bad = lr_heads(r["short"]).count(False)
        seeds = "1 次（没有随机性）" if bad == 0 else f"1 次（没有随机性；6 个头里有 {bad} 个到了 1,000 次迭代上限，没完全收敛）"
    d = "—" if r["is_base"] else f"{r['delta']:+.4f}"
    print(f"| {m} | {r['short']} | {r['mean']:.4f} | {seeds} | {d} | {B(r['rule2'])} | "
          f"{r['dir_auc']:.3f}（{r['dir_lo']:.3f}–{r['dir_hi']:.3f}） | {B(r['rule1'])} |")
