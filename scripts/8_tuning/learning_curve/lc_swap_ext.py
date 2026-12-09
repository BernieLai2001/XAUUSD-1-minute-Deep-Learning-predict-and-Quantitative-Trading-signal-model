# 补跑到一样长之后：先核对补跑的曲线前面那段和原来较短的曲线逐点一样（所有记录项），全部一样才替换
#   原来较短的移到 runs_short/ 留底；补跑的移进 runs/（画图、读数脚本不用改）
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFGS = ["conv1d_60", "conv1d_30", "mlp_cur", "mlp_l7", "mlp_all60"]
worst, npts = 0.0, 0
for c in CFGS:
    for s in (42, 43, 44):
        a = json.load(open(HERE / "runs" / c / f"seed{s}.json"))
        b = json.load(open(HERE / "runs_ext" / c / f"seed{s}.json"))
        sa, sb = a["curve"]["step"], b["curve"]["step"]
        common = [x for x in sa if x in sb]
        assert len(common) >= len(sa) - 1, (c, s)           # 只有原来最后那个不满 100 步的点（如第 2,715 步）对不上
        assert b["steps"] > a["steps"], (c, s, a["steps"], b["steps"])
        for k in a["curve"]:
            if k == "step":
                continue
            d = max(abs(a["curve"][k][sa.index(x)] - b["curve"][k][sb.index(x)]) for x in common)
            worst = max(worst, d)
        npts += len(common)
        assert b["check"]["orig_best_step"] == a["check"]["orig_best_step"]
print(f"核对：15 次补跑，和原来较短的曲线在 {npts} 个共同记录点上、所有记录项（loss、方向 AUC、主要指标、训练时的平均 loss）最大差 {worst:.2e}")
if worst > 0:
    sys.exit("有差别，不替换")
for c in CFGS:
    (HERE / "runs_short").mkdir(exist_ok=True)
    shutil.move(str(HERE / "runs" / c), str(HERE / "runs_short" / c))
    shutil.move(str(HERE / "runs_ext" / c), str(HERE / "runs" / c))
print("已替换：", ", ".join(CFGS), "（原来较短的在 runs_short/）")
