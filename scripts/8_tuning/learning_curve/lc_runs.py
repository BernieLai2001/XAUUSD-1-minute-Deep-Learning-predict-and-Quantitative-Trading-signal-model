# "往回看多久"测试的 learning curve（2026-12-04，用户要求：训练集和 val1 的 loss、方向 AUC 随 epoch 的变化）
#   原来的训练只存了最好那一步的结果，没有存每一步训练集上的 loss 和方向 AUC，所以照原样重跑一遍，边跑边记：
#     每 100 步（约 0.11 个 epoch；1 个 epoch = 905 步）记一次：
#       val1（24,349 个样本）和训练集里固定抽的 24,000 个样本（抽法和 4.8 相同：default_rng(种子)）上的
#       loss（屏蔽空标签的交叉熵，不含 L2 惩罚项，和选最好一步用的是同一个）、方向 AUC、主要指标
#   训练方法、结构、种子和原来完全相同（照抄 lookback/deep_lookback.py 和 zoo/model_zoo.py），所以前面的曲线应和原来一模一样；
#   同一个设置的 3 个种子都跑到原来用过的最多步数（原来有的种子因为最好的一步在最后而把步数加倍过），这样 3 条曲线一样长，可以取平均
#   只用训练集和 val1，不碰 val2 和测试集 B；不改项目文件
#   用法：python lc_runs.py --seed 42 --jobs conv1d:60,lstm:60,...
#   补跑到一样长（2026-12-04 用户要求同一个模型的几条线一样长）：--jobs conv1d:60:5430,... --out runs_ext
#     第三段 = 跑多少步（不给就是原来 3 个种子里最多的步数）；前面那段曲线应和原来一模一样（lc_plot.py 按步数对齐核对）
from pathlib import Path as _Path  # 仓库里的相对位置（调参时这里写的是本机临时文件夹的绝对路径）
_TUNE = _Path(__file__).resolve().parents[1]   # scripts/8_tuning
_ROOT = _TUNE.parents[1]   # 项目根目录
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = Path(str(_TUNE / "early"))
REG = Path(str(_ROOT / "results/regularization/runs"))
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "scripts/7_models"))
sys.path.insert(0, str(OLD / "zoo"))
sys.path.insert(0, str(OLD / "lookback"))
import deep_lookback as DL
from gold_dl import experiment as ex
from gold_dl.evaluation import naive_probs
from sklearn.metrics import roc_auc_score

OUT = HERE / "runs"
EVAL_EVERY, L2 = 100, 1e-3


def orig_stem(name, var, s):
    """原来那次训练的记录"""
    if var == "60" and name in ("conv1d", "lstm"):
        return REG / name / f"l20.001_seed{s}"
    if (name, var) in (("mlp", "l7"), ("bilstm", "60"), ("transformer", "60")):
        return OLD / "zoo" / "runs" / name / f"seed{s}"
    return OLD / "lookback" / "runs" / f"{name}_{var}" / f"seed{s}"


def build(name, var, F):
    import keras
    if name == "mlp" and var == "l7":              # 4.8 的浅层神经网络（7 个时间点）
        import model_zoo as Z
        return Z.build("mlp", 60, F), keras.optimizers.Adam(1e-3)
    return DL.build(name, var, F)                  # 其余和 deep_lookback.py 完全相同（60 分钟的 conv1d / lstm = 正则化测试的结构）


def lookback(name, var):
    return 60 if name == "mlp" or var == "60" else int(var)


def sm(l):
    z = l - l.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def masked_ce(logits, y):
    z = logits - logits.max(-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    m = y >= 0
    return float(-np.take_along_axis(logp, np.maximum(y, 0)[..., None], -1)[..., 0][m].mean())


def dir_auc(p, y):
    """和 zoo_report.py 相同：6 个头里碰到上下边界的样本，用"先碰上边界"的相对概率排序，算 AUC，6 个头平均"""
    out = []
    for j in range(6):
        hit = (y[:, j] == 0) | (y[:, j] == 1)
        out.append(roc_auc_score(y[hit, j] == 0, p[hit, j, 0] / (p[hit, j, 0] + p[hit, j, 1])))
    return float(np.mean(out))


def run(arr, pn, name, var, seed, steps=None, out=OUT):
    import keras
    from gold_dl.data_pipeline import make_dataset, masked_sparse_ce
    from gold_dl.models.deep import xy
    f = out / f"{name}_{var}" / f"seed{seed}.json"
    if f.exists():
        return
    orig = [json.load(open(f"{orig_stem(name, var, s)}.json")) for s in (42, 43, 44)]
    steps = steps or max(r["steps"] for r in orig)  # 默认：3 个种子都跑到原来用过的最多步数
    mine = orig[(42, 43, 44).index(seed)]
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    L = lookback(name, var)
    rng = np.random.default_rng(seed)
    ev_idx = np.sort(rng.choice(len(arr["end_train"]), 24000, replace=False))
    a = {"X_all": arr["X_all"], "end_train": arr["end_train"], "y_train": arr["y_train"],
         "end_trev": arr["end_train"][ev_idx], "y_trev": arr["y_train"][ev_idx],
         "end_val1": arr["end_val1"], "y_val1": arr["y_val1"]}
    ys = {"train": a["y_trev"], "val1": a["y_val1"]}
    ds_tr = xy(make_dataset(a, "train", lookback=L, seed=seed)).repeat()
    ds_ev = {"train": xy(make_dataset(a, "trev", batch=1024, lookback=L)).cache(),
             "val1": xy(make_dataset(a, "val1", batch=1024, lookback=L)).cache()}
    model, opt = build(name, var, arr["X_all"].shape[1])
    model.compile(optimizer=opt, loss=masked_sparse_ce)
    curve = {"step": [], "train_running": [], **{f"{k}_{m}": [] for k in ys for m in ("loss", "dir_auc", "primary")}}
    t0 = time.time()
    it = iter(ds_tr)
    for s0 in range(0, steps, EVAL_EVERY):
        n = min(EVAL_EVERY, steps - s0)
        losses = [float(model.train_on_batch(*next(it))) for _ in range(n)]
        curve["step"].append(s0 + n)
        curve["train_running"].append(float(np.mean(losses)))
        for k, d in ds_ev.items():
            lg = model.predict(d, verbose=0)
            curve[f"{k}_loss"].append(masked_ce(lg, ys[k]))
            curve[f"{k}_dir_auc"].append(dir_auc(sm(lg), ys[k]))
            curve[f"{k}_primary"].append(float(ex.primary(lg, ys[k], pn)))
    # 核对：原来那次训练范围内，val1 loss 曲线应完全一样；最好的一步也应一样
    n0 = len(mine["curve"]["val1"])
    v_new, v_old = np.array(curve["val1_loss"][:n0]), np.array(mine["curve"]["val1"])
    best_new = curve["step"][int(np.argmin(v_new))]
    chk = {"orig_steps": mine["steps"], "orig_best_step": mine["best_step"], "orig_val1_primary": mine["val1_primary"],
           "val1_loss_max_abs_diff": float(np.abs(v_new - v_old).max()), "best_step_same": best_new == mine["best_step"],
           "val1_primary_at_orig_best": curve["val1_primary"][curve["step"].index(mine["best_step"])]}
    if "train_eval" in mine["curve"]:
        chk["train_loss_max_abs_diff"] = float(np.abs(np.array(curve["train_loss"][:n0]) - np.array(mine["curve"]["train_eval"])).max())
    rec = {"model": name, "var": var, "seed": seed, "lookback": L, "steps": steps, "steps_per_epoch": int(np.ceil(len(arr["end_train"]) / 256)),
           "params": int(model.count_params()), "seconds": time.time() - t0, "check": chk, "curve": curve}
    f.parent.mkdir(parents=True, exist_ok=True)
    json.dump(rec, open(f, "w"))
    print(f"[{name}:{var}] seed {seed}: {steps} steps, check {chk} ({rec['seconds']:.0f}s)", flush=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--seed", type=int, required=True)
    pa.add_argument("--jobs", required=True)
    pa.add_argument("--out", default=str(OUT))
    args = pa.parse_args()
    arr, _ = ex.load()
    pn = naive_probs(arr["y_train"])
    for job in args.jobs.split(","):
        name, var, *st = job.split(":")
        run(arr, pn, name, var, args.seed, int(st[0]) if st else None, Path(args.out))
    print(f"seed {args.seed}: all done", flush=True)


if __name__ == "__main__":
    main()
