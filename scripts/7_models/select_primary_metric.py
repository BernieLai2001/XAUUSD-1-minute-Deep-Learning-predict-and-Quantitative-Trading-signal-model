# 按 M4规划.docx 2.1.5 的 10 步，从 49 个候选指标里选出主要指标；选指标在训练 M4 的模型之前，所以不用 M4 训练好的模型
#   python scripts/7_models/select_primary_metric.py      （处理环境；先运行 metric_selection_train.py，得到 17 组预测）
# 数据只用训练集最后 19 个交易日（训练集内部切分的后一段）；不用验证集和测试集；概率不校准
#   第 2 步：同样 19 天的真实标签生成"好坏已知"的模拟预测（检查一、检查二，各重复 20 次）
#   第 3–10 步：17 组固定设置模型的预测（见 metric_selection_train.py）
# 输出 results/m4/metric_selection/tables/metric_selection_*.csv
import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from gold_dl.config import path
from gold_dl.evaluation import softmax
from gold_dl.timeutil import trade_date

R = path("results", "m4") / "metric_selection"
TAB = R / "tables"
TAB.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20261122)
NB = 500            # AUC 用的概率分箱数（宽 0.002），箱内的正负样本对按一半计
CLIP = 1e-7         # log-loss 的概率下限（规划第 2 节）
# 第 6 步的改动：A 打乱，和 4 种大小的 B 加噪声（每个概率加 N(0, sd²)，截到 ≥ 1e-7 后重新归一化）；每种改动重复 REPS 次
# 噪声大小不只取一个：只用一个大小时，哪些候选通过会随大小变化（0.05 及以上准确率才通过），只随机一次结果也会随随机数变化
CHANGES = [("A", None), ("B0.01", 0.01), ("B0.02", 0.02), ("B0.05", 0.05), ("B0.1", 0.1)]
REPS = 5
B5 = 1000           # 第 5、6 步 bootstrap 次数
B8 = 200            # 第 8 步重复次数

MODELS = ["naive", "logreg", "lgbm", "conv1d", "conv1d_do02", "lstm", "lstm_do02"]
NAME = {"naive": "朴素模型", "logreg": "逻辑回归", "lgbm": "LightGBM", "conv1d": "Conv1D，不加 dropout",
        "conv1d_do02": "Conv1D，加 dropout", "lstm": "单层 LSTM，不加 dropout", "lstm_do02": "单层 LSTM，加 dropout"}

# ---------- 读 17 组预测（训练集后一段的 19 天）----------
runs, probs = [], []
for m in MODELS:
    for p in sorted((R / "preds").glob(f"{m}_seed*.npz")):
        z = np.load(p)
        runs.append((m, p.stem.split("_seed")[1]))
        probs.append(softmax(z["logits"].astype(np.float64)))
        y, tns = z["y"], z["time_ns"]
assert len(runs) == 17, runs
days = np.asarray(trade_date(pd.DatetimeIndex(tns)))
UD = np.unique(days)
D = len(UD)
di = np.searchsorted(UD, days)
NAIVE = 0
REAL = list(range(1, len(runs)))          # 16 次非朴素运行
print(f"{len(runs)} 组预测，训练集后一段 {len(y):,} 个样本，{D} 个交易日")
PI = probs[NAIVE][0]                      # [6, 3] 每个头前一段的类别比例 = 朴素模型
SIM_REPS = 20



def degrade(p, sd):
    if sd is None:
        return p[RNG.permutation(len(p))]                                # A 打乱：样本之间的预测随机打乱
    q = np.clip(p + RNG.normal(0, sd, p.shape), CLIP, None)              # B 加噪声
    return q / q.sum(-1, keepdims=True)


# ---------- 每组预测、每个头、每个交易日的充分统计量 ----------
def day_stats(p):
    cm = np.zeros((6, D, 3, 3)); ll = np.zeros((6, D)); br = np.zeros((6, D))
    hist = np.zeros((6, D, 3, 2, NB), np.float32)
    for h in range(6):
        m = y[:, h] >= 0
        yy, pp, dd = y[m, h], p[m, h], di[m]
        pred = pp.argmax(1)
        np.add.at(cm[h], (dd, yy, pred), 1)
        np.add.at(ll[h], dd, -np.log(np.clip(pp[np.arange(len(yy)), yy], CLIP, 1)))
        np.add.at(br[h], dd, ((pp - np.eye(3)[yy]) ** 2).sum(1))
        b = np.minimum((pp * NB).astype(int), NB - 1)
        for c in range(3):
            np.add.at(hist[h], (dd, c, (yy != c).astype(int), b[:, c]), 1)   # [.., 0 = 正例, 1 = 负例, 箱]
    return cm, ll, br, hist


ST = [day_stats(p) for p in probs]
DEG_IDX = {}
for ch, sd in CHANGES:                    # 改动后的预测只留统计量，不留概率本身（省内存）
    for rep in range(REPS):
        for s in REAL:
            DEG_IDX[(ch, rep, s)] = len(ST)
            ST.append(day_stats(degrade(probs[s], sd)))
print(f"第 4 步：{len(CHANGES)} 种改动 × {REPS} 次 × {len(REAL)} 次运行 = {len(DEG_IDX)} 组改动后的预测")
CM = np.stack([s[0] for s in ST]); LL = np.stack([s[1] for s in ST]); BR = np.stack([s[2] for s in ST])
HI = np.stack([s[3] for s in ST])
del ST


# ---------- 由聚合后的统计量算 17 个基础指标（每个头一个值） ----------
def auc_from_hist(pos, neg):
    """pos, neg [..., NB]：同一个箱内的正负对按一半计"""
    below = np.cumsum(neg, -1) - neg
    num = (pos * (below + 0.5 * neg)).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / (pos.sum(-1) * neg.sum(-1))


BASE = ["acc_all", "prec_sl", "rec_tp", "rec_sl", "rec_to", "rec_macro", "f1_tp", "f1_sl", "f1_to", "f1_macro",
        "auc_tp", "auc_sl", "auc_to", "auc_macro", "auc_all", "logloss", "brier"]
LOWER = {"logloss", "brier"}


def base_metrics(cm, ll, br, hist):
    """cm [..., 3, 3]、ll/br [...]、hist [..., 3, 2, NB] → [..., 17]"""
    with np.errstate(invalid="ignore", divide="ignore"):
        n = cm.sum((-1, -2))
        tp = np.diagonal(cm, axis1=-2, axis2=-1)
        npred, ntrue = cm.sum(-2), cm.sum(-1)
        prec, rec = tp / npred, tp / ntrue
        f1 = 2 * tp / (npred + ntrue)
        auc = auc_from_hist(hist[..., 0, :], hist[..., 1, :])
        auc_all = auc_from_hist(hist[..., 0, :].sum(-2), hist[..., 1, :].sum(-2))
        out = [tp.sum(-1) / n, prec[..., 1], rec[..., 0], rec[..., 1], rec[..., 2], rec.mean(-1),
               f1[..., 0], f1[..., 1], f1[..., 2], f1.mean(-1), auc[..., 0], auc[..., 1], auc[..., 2], auc.mean(-1),
               auc_all, ll / n, br / n]
    return np.stack(out, -1)


# ---------- 49 个候选 = 基础指标 × 3 种汇总方式，去掉规划表里已排除的格子 ----------
AGG = ["avg", "rel_of_avg", "avg_of_rel"]
AGG_ZH = {"avg": "6 个头平均", "rel_of_avg": "平均相对于基准的改进", "avg_of_rel": "6 个头相对于各自基准的平均改进"}
EXCL = {(b, a) for b in ["acc_tp", "acc_sl", "acc_to", "acc_macro"] for a in AGG}   # 不在 BASE 里，已排除
EXCL |= {("rec_sl", "rel_of_avg"), ("rec_sl", "avg_of_rel")}
CANDS = [(b, a) for b in BASE for a in AGG if (b, a) not in EXCL]
assert len(CANDS) == 49
BZH = {"acc_all": "准确率·整体", "prec_sl": "精确率·止损", "rec_tp": "召回率·止盈", "rec_sl": "召回率·止损", "rec_to": "召回率·到期",
       "rec_macro": "召回率·宏平均", "f1_tp": "F1·止盈", "f1_sl": "F1·止损", "f1_to": "F1·到期", "f1_macro": "F1·宏平均",
       "auc_tp": "AUC·止盈", "auc_sl": "AUC·止损", "auc_to": "AUC·到期", "auc_macro": "AUC·宏平均", "auc_all": "AUC·整体",
       "logloss": "log-loss", "brier": "Brier score"}
cname = lambda c: f"{BZH[c[0]]}｜{AGG_ZH[c[1]]}"


def rel(v, v0, lower):
    with np.errstate(invalid="ignore", divide="ignore"):
        return 1 - v / v0 if lower else (v - v0) / (1 - v0)


def candidates(bm, naive_bm):
    """bm [..., 6, 17]，naive_bm [6, 17] 或与 bm 同形状 → [..., 49]，统一成"越大越好"（log-loss、Brier 的平均取负）"""
    cols = []
    for b, a in CANDS:
        k = BASE.index(b); lo = b in LOWER
        v, v0 = bm[..., k], naive_bm[..., k]
        if a == "avg":
            x = v.mean(-1); cols.append(-x if lo else x)
        elif a == "rel_of_avg":
            cols.append(rel(v.mean(-1), v0.mean(-1), lo))
        else:
            cols.append(rel(v, v0, lo).mean(-1))
    return np.stack(cols, -1)


def scores(w, sets):
    """w [K, D] 交易日权重 → 每组预测的 49 个候选 [K, len(sets), 49]"""
    cm = np.einsum("kd,shdij->kshij", w, CM[sets]); ll = np.einsum("kd,shd->ksh", w, LL[sets])
    br = np.einsum("kd,shd->ksh", w, BR[sets])
    hi = np.einsum("kd,shdcpb->kshcpb", w.astype(np.float32), HI[sets])
    bm = base_metrics(cm, ll, br, hi)                       # [K, S, 6, 17]
    nb = base_metrics(np.einsum("kd,hdij->khij", w, CM[NAIVE]), np.einsum("kd,hd->kh", w, LL[NAIVE]),
                      np.einsum("kd,hd->kh", w, BR[NAIVE]), np.einsum("kd,hdcpb->khcpb", w.astype(np.float32), HI[NAIVE]))
    return candidates(bm, nb[:, None])


def rank_desc(x):
    return rankdata(-x, method="min")                        # 1 = 最好，并列取最小名次


ORIG = list(range(len(runs)))
GROUP = [MODELS.index(m) for m, _ in runs]                   # 每组预测属于哪个模型
PAIRS = list(itertools.combinations(range(len(MODELS)), 2))


def model_means(sc):
    """[K, 17, 49] → [K, 7, 49]：有多个种子的模型取均值"""
    return np.stack([sc[:, [i for i, g in enumerate(GROUP) if g == j]].mean(1) for j in range(len(MODELS))], 1)


def steps_5_6(dmask, full_sc):
    """在给定交易日上做 B5 次按交易日分块 bootstrap；返回第 7 步一致比例、第 8 步平均等级相关，形状 [49]"""
    idx = np.flatnonzero(dmask)
    agree = np.zeros(49); rho = np.zeros(49)
    full_m = model_means(full_sc[None])[0]
    full_rank = rankdata(-np.nan_to_num(full_sc, nan=-np.inf), axis=0)
    sgn_full = np.stack([np.sign(full_m[i] - full_m[j]) for i, j in PAIRS])        # [21, 49]
    done = 0
    while done < B5:
        k = min(100, B5 - done)
        w = np.zeros((k, D))
        for r in range(k):
            np.add.at(w[r], RNG.choice(idx, len(idx)), 1)
        sc = scores(w, ORIG)                                                        # [k, 17, 49]
        mm = model_means(sc)
        sg = np.stack([np.sign(mm[:, i] - mm[:, j]) for i, j in PAIRS], 1)          # [k, 21, 49]
        agree += (sg == sgn_full[None]).mean(1).sum(0)
        # 等级相关 = 两组名次（并列取平均名次）的 Pearson 相关；有空值或名次全相同时记为 0
        rb = rankdata(-np.nan_to_num(sc, nan=-np.inf), axis=1)                      # [k, 17, 49]
        a = rb - rb.mean(1, keepdims=True); b = full_rank - full_rank.mean(0, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            r_ = (a * b[None]).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(0)[None])
        r_[np.isnan(sc).any(1)] = 0
        rho += np.nan_to_num(r_, nan=0).sum(0)
        done += k
    return agree / B5, rho / B5


def steps_3_4(dmask):
    """第 5 步（朴素满分 / 朴素第一）和第 6 步（每种改动下 >10% 的运行不变或变好）"""
    w = dmask[None].astype(float)
    sc = scores(w, ORIG)[0]                                                         # [17, 49]
    nb_raw = base_metrics(CM[NAIVE][:, dmask].sum(1), LL[NAIVE][:, dmask].sum(1), BR[NAIVE][:, dmask].sum(1),
                          HI[NAIVE][:, dmask].sum(1))                               # [6, 17]
    full = np.array([a == "avg" and b not in LOWER and np.isclose(nb_raw[:, BASE.index(b)].mean(), 1) for b, a in CANDS])
    first = np.array([sc[NAIVE, c] >= np.nanmax(sc[:, c]) for c in range(49)])
    p3 = ~(full | first)
    bad = {}
    for ch, _ in CHANGES:
        dsc = scores(w, [DEG_IDX[(ch, rep, s)] for rep in range(REPS) for s in REAL])[0]   # [REPS × 16, 49]
        worse = dsc < np.tile(sc[REAL], (REPS, 1))                                  # 越大越好，变差 = 变小；NaN 算不变
        bad[ch] = 1 - worse.mean(0)
    p4 = np.all([bad[ch] <= 0.10 for ch, _ in CHANGES], 0)
    return sc, full, first, p3, bad, p4


def step7(pool, s5, s6):
    pool = [c for c in pool if not np.isnan(s5[c])]
    if not pool:
        return None
    o = sorted(pool, key=lambda c: -s5[c])
    if len(o) > 1 and s5[o[0]] - s5[o[1]] < 0.02:
        return o[0] if s6[o[0]] >= s6[o[1]] else o[1]
    return o[0]



def sim_scores(p):
    """一组模拟预测在全部 19 天上的 49 个候选"""
    cm, ll, br, hi = day_stats(p)
    bm = base_metrics(cm.sum(1), ll.sum(1), br.sum(1), hi.sum(1))
    nb = base_metrics(CM[NAIVE].sum(1), LL[NAIVE].sum(1), BR[NAIVE].sum(1), HI[NAIVE].sum(1))
    return candidates(bm[None], nb[None])[0]


def simulate(rng, d, taus):
    """规划第 2 步：u = d × [c 是真实类别] + ε，ε ~ N(0, 1)；p = softmax(ln π + τ × u)。没有标签的头用不到，照样生成"""
    onehot = np.eye(3)[np.maximum(y, 0)]                                            # [N, 6, 3]
    u = d * onehot + rng.normal(0, 1, onehot.shape)
    return [softmax(np.log(PI)[None] + t * u) for t in taus]


def step2_checks():
    """检查一：d = 0、0.1、0.2、0.3、0.5（τ = d）相邻 4 对都排对；检查二：d = 0.3 时 τ = 0.3 严格好于 τ = 0.15 和 0.6。
    各重复 SIM_REPS 次（不同随机种子），至少 18 次才通过；分数完全相同算没排对。每个模拟模型的噪声 ε 各自独立抽取，
    检查二的 3 个模型共用同一组信号 u（信号强度相同、只改自信程度）"""
    rng = np.random.default_rng(20261123)
    ds = [0, 0.1, 0.2, 0.3, 0.5]
    ok1, ok2, rows = np.zeros(49), np.zeros(49), []
    for r in range(SIM_REPS):
        sc1 = np.stack([sim_scores(simulate(rng, d, [d])[0]) for d in ds])           # [5, 49]
        good1 = np.all(sc1[1:] > sc1[:-1], 0)
        sc2 = np.stack([sim_scores(p) for p in simulate(rng, 0.3, [0.15, 0.3, 0.6])])  # [3, 49]
        good2 = (sc2[1] > sc2[0]) & (sc2[1] > sc2[2])
        ok1 += good1; ok2 += good2
        rows += [{"rep": r, "check": 1, "set": f"d={d}", **{cname(c): sc1[k, j] for j, c in enumerate(CANDS)}} for k, d in enumerate(ds)]
        rows += [{"rep": r, "check": 2, "set": f"tau={t}", **{cname(c): sc2[k, j] for j, c in enumerate(CANDS)}}
                 for k, t in enumerate([0.15, 0.3, 0.6])]
        print(f"第 2 步模拟 {r + 1}/{SIM_REPS}", flush=True)
    pd.DataFrame(rows).to_csv(TAB / "metric_selection_sim_scores.csv", index=False)
    return ok1, ok2


if __name__ == "__main__":
    allday = np.ones(D, bool)
    # 第 2 步：模拟预测的检查一、检查二
    n_ok1, n_ok2 = step2_checks()
    p_sim = (n_ok1 >= 18) & (n_ok2 >= 18)
    # 第 3 步：可计算性
    sc_full = scores(allday[None].astype(float), ORIG)[0]                           # [17, 49]
    p3c = ~np.isnan(sc_full).any(0) & ~np.isinf(sc_full).any(0)
    # 第 7、8 步的得分（第 4 步要用第 8 步）
    s7, s8 = steps_5_6(allday, sc_full)
    # 第 4 步：冗余（只在通过第 2、3 步的候选里），排名相关 ≥ 0.95 的连成一组，组内留第 8 步最高的
    ok = np.flatnonzero(p_sim & p3c)
    rep, groups = {}, {}
    if len(ok):
        rk = np.stack([rankdata(-sc_full[:, c]) for c in ok], 1)
        rho = spearmanr(rk).statistic if len(ok) > 2 else (np.ones((len(ok), len(ok))) if len(ok) == 1 else
                                                           np.array([[1, spearmanr(rk[:, 0], rk[:, 1])[0]]] * 2))
        parent = list(range(len(ok)))
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]; i = parent[i]
            return i
        for i in range(len(ok)):
            for j in range(i + 1, len(ok)):
                if rho[i, j] >= 0.95:
                    parent[find(i)] = find(j)
        for i, c in enumerate(ok):
            groups.setdefault(find(i), []).append(c)
        for g in groups.values():
            r = max(g, key=lambda c: s8[c])
            for c in g:
                rep[c] = r
    p4 = np.array([c in rep and rep[c] == c for c in range(49)])
    # 第 5、6 步
    _, full, first, p5, bad, p6 = steps_3_4(allday)
    pool = [c for c in range(49) if p4[c] and p5[c] and p6[c]]
    win = step7(pool, s7, s8)
    print("第 9 步胜者：", cname(CANDS[win]) if win is not None else None)

    tab = pd.DataFrame({"候选": [cname(c) for c in CANDS], "base": [c[0] for c in CANDS], "agg": [c[1] for c in CANDS],
                        "检查一_排对次数": n_ok1, "检查二_排对次数": n_ok2, "第2步通过": p_sim, "第3步通过": p3c,
                        "第4步所在组代表": [cname(CANDS[rep[c]]) if c in rep else "" for c in range(49)],
                        "第4步通过": p4, "朴素满分": full, "朴素排第一": first, "第5步通过": p5,
                        **{f"{ch}_不变或变好比例": bad[ch] for ch, _ in CHANGES}, "第6步通过": p6,
                        "第7步一致比例": s7, "第8步平均等级相关": s8})
    for s, (m, sd) in enumerate(runs):
        tab[f"{m}/{sd}"] = sc_full[s]
    tab.to_csv(TAB / "metric_selection_candidates.csv", index=False)

    # 第 10 步：19 天随机分两半，重复 B8 次；每半各自做第 5–9 步（候选为第 2–4 步之后剩下的）
    pool24 = [c for c in range(49) if p4[c]]
    rows = []
    for t in range(B8):
        perm = RNG.permutation(D)
        winners = []
        for part in (perm[: D // 2], perm[D // 2:]):
            dm = np.zeros(D, bool); dm[part] = True
            sch, _, _, q5, _, q6 = steps_3_4(dm)
            a7, a8 = steps_5_6(dm, sch)
            winners.append(step7([c for c in pool24 if q5[c] and q6[c]], a7, a8))
        rows.append({"rep": t, "half_a": cname(CANDS[winners[0]]) if winners[0] is not None else "",
                     "half_b": cname(CANDS[winners[1]]) if winners[1] is not None else "", "same": winners[0] == winners[1]})
        if t % 10 == 9:
            print(f"第 10 步 {t + 1}/{B8}，目前一致比例 {np.mean([r['same'] for r in rows]):.3f}", flush=True)
    s10 = pd.DataFrame(rows)
    s10.to_csv(TAB / "metric_selection_step10.csv", index=False)
    summ = {"n_samples": int(len(y)), "days": int(D), "step9_winner": cname(CANDS[win]) if win is not None else None,
            "step10_same_rate": float(s10.same.mean()), "pass_step2": int(p_sim.sum()), "pool_after_2_4": len(pool24),
            "pool_after_2_6": len(pool), "groups": [[cname(CANDS[c]) for c in g] for g in groups.values()]}
    json.dump(summ, open(TAB / "metric_selection_summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "groups"}, ensure_ascii=False))
