# LightGBM（4 年数据）结果汇总：和 report_cbl.py 同一个 val1、同一套交易日重抽样（200 次，随机种子 0）
#   规则 2：best 对 LightGBM default；另外两者都和 CNN-BiLSTM 默认（results_h200/summary.json 的 s0）比
#   用法：python tools/report_lgbm.py → results_lgbm/summary.json
import json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]
sys.argv = [sys.argv[0], str(HERE / "results_h200")]
src = open(HERE / "tools" / "report_cbl.py").read().split("ONE = np.ones")[0]   # 只借用读数据、重抽样权重 W、dir_auc_w
exec(compile(src, "report_cbl_head", "exec"))
RES = HERE / "results_lgbm" / "runs_lgbm"
ONE = np.ones((1, len(y1)))
cbl = json.load(open(HERE / "results_h200" / "summary.json"))
c0 = next(r for r in cbl["rows"] if r["step"] == "s0")
rows = {}
for var in ("default", "best"):
    prim, est, bs, recs = [], [], [], []
    for s in SEEDS:
        r = json.load(open(RES / f"lgbm_{var}" / f"seed{s}.json"))
        lg = np.load(RES / f"lgbm_{var}" / f"seed{s}.npz")["val1_logp"].astype(np.float64)
        v = float(ex.primary(lg, y1, pn)); assert abs(v - r["val1_primary"]) < 2e-4
        p = np.exp(lg); prim.append(v); est.append(dir_auc_w(p, ONE)[0]); bs.append(dir_auc_w(p, W)); recs.append(r)
    lo, hi = np.percentile(np.mean(bs, 0), [2.5, 97.5])
    rows[var] = {"seeds": prim, "mean": float(np.mean(prim)), "sd": float(np.std(prim, ddof=1)), "dir_auc": float(np.mean(est)),
                 "dir_lo": float(lo), "dir_hi": float(hi), "rule1": bool(lo > 0.5), "n_inputs": recs[0]["n_inputs"],
                 "best_rounds": [[h["best"] for h in r["heads"]] for r in recs], "hit_cap": any(h["hit_cap"] for r in recs for h in r["heads"]),
                 "minutes": [r["seconds"] / 60 for r in recs]}
def rule2(r, base):
    d = r["mean"] - base
    return d, ("更好" if d > 0.001 and min(r["seeds"]) > base else "更差" if d < -0.001 else "差不多")
for var, r in rows.items():
    r["delta_vs_lgbm_default"], r["rule2_vs_lgbm_default"] = rule2(r, rows["default"]["mean"])
    r["delta_vs_cbl"], r["rule2_vs_cbl"] = rule2(r, c0["mean"])
    print(var, json.dumps({k: v for k, v in r.items() if k != "best_rounds"}, ensure_ascii=False, default=float))
print("CNN-BiLSTM s0", c0["mean"], c0["seeds"], c0["dir_auc"], c0["dir_lo"], c0["dir_hi"])
json.dump({"rows": rows, "cbl_s0": c0}, open(HERE / "results_lgbm" / "summary.json", "w"), ensure_ascii=False, indent=1)
