# 第 1 步：同一个模型的几条线补跑到一样长（2026-12-04 用户要求"补跑到一样长再发图"）
#   按早停规则（P = 10），每个种子、每种取法停的地方不一样；对每个模型，取它所有取法、所有种子里跑得最长的那个长度 L，
#   其余的用 lc_runs.py 从头重跑到 L（训练是确定的，前面那段应和早停那次一模一样，之后核对）
#   早停选中的那一步和主要指标不变（都在停之前）；补跑只是为了把"停了之后如果继续练会怎样"也画出来
#   输出每行"种子 模型:取法:步数"，按估计用时从长到短排（长的先开始，6 个进程更均衡）
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = {"conv1d": ["60", "15", "30"], "lstm": ["60", "15", "30"], "mlp": ["l7", "cur", "m15", "all60"]}
jobs = []
for m, vs in MODELS.items():
    rs = [json.load(open(HERE / "runs_es" / f"{m}_{v}" / f"seed{s}.json")) for v in vs for s in (42, 43, 44)]
    Lm = max(r["ran_steps"] for r in rs)
    need = [r for r in rs if r["ran_steps"] < Lm]
    est = sum(Lm * r["seconds"] / r["ran_steps"] for r in need)
    print(f"{m}: 最长 {Lm} 步（{Lm / 905:.1f} 个 epoch）；要补跑 {len(need)} 次，估计共 {est / 60:.0f} 分钟（单个进程算）", file=sys.stderr)
    jobs += [(Lm * r["seconds"] / r["ran_steps"], r["seed"], f"{m}:{r['var']}:{Lm}") for r in need]
for t, s, j in sorted(jobs, reverse=True):
    print(s, j)
