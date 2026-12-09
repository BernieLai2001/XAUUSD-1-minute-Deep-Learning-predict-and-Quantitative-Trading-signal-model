# 第 1 步（用过去哪些分钟）的深度模型按"早停"重跑（2026-12-04 用户要求：不固定训练多久，一直跑到早停规则让它停）
#   早停规则：每 100 步在 val1 上算一次 loss；连续 P 个 epoch（P × 905 步）都没有创新低就停，用 val1 loss 最低的那一步
#   这里按最宽的 P_MAX = 10 个 epoch 跑（另设 100 个 epoch 的安全上限，正常碰不到）。P = 1–10 的结果都能从同一次训练里算出来：
#     同样的种子下，前面每一步的训练和什么时候停无关（一模一样），P 小只是更早停下；选中的一步一定是某次"创新低"
#   每次创新低都把 val1 的预测先留在内存里；跑完后只存 P = 1–10 各自选中的那几步的预测（算方向 AUC 的区间要用）
#   和 lc_runs.py 一样每 100 步记训练集（固定抽的 24,000 个样本）和 val1 的 loss、方向 AUC、主要指标，画 learning curve 用
#   训练方法、结构、种子和原来完全相同（直接用 lc_runs.py 里的函数）；只用训练集和 val1，不碰 val2 和测试集 B；不改项目文件
#   用法：python es_runs.py --seed 42 --jobs conv1d:60,lstm:15,...
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lc_runs as LC  # noqa: E402  （同样的 build、lookback、masked_ce、dir_auc、sm 和数据路径）
from gold_dl import experiment as ex  # noqa: E402
from gold_dl.evaluation import naive_probs  # noqa: E402

OUT = Path(os.environ.get("ES_OUT", HERE / "runs_es"))         # 环境变量只在试跑时用（试跑写到别的文件夹）
EVAL_EVERY, SPE = 100, 905
P_MAX, CAP_EPOCHS = int(os.environ.get("ES_PMAX", 10)), int(os.environ.get("ES_CAP", 100))


def select(steps, val1_loss, P):
    """早停规则：连续 P 个 epoch 没有创新低就停；返回（停在第几步，选中第几步的下标）。没停（到安全上限）时停的那步是 None"""
    b = 0
    for i in range(len(steps)):
        if val1_loss[i] < val1_loss[b]:
            b = i
        if steps[i] - steps[b] >= P * SPE:
            return steps[i], b
    return None, b


def run(arr, pn, name, var, seed):
    import keras
    from gold_dl.data_pipeline import make_dataset, masked_sparse_ce
    from gold_dl.models.deep import xy
    f = OUT / f"{name}_{var}" / f"seed{seed}.json"
    if f.exists():
        return
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    L = LC.lookback(name, var)
    rng = np.random.default_rng(seed)
    ev_idx = np.sort(rng.choice(len(arr["end_train"]), 24000, replace=False))
    a = {"X_all": arr["X_all"], "end_train": arr["end_train"], "y_train": arr["y_train"],
         "end_trev": arr["end_train"][ev_idx], "y_trev": arr["y_train"][ev_idx],
         "end_val1": arr["end_val1"], "y_val1": arr["y_val1"]}
    ys = {"train": a["y_trev"], "val1": a["y_val1"]}
    ds_tr = xy(make_dataset(a, "train", lookback=L, seed=seed)).repeat()
    ds_ev = {"train": xy(make_dataset(a, "trev", batch=1024, lookback=L)).cache(),
             "val1": xy(make_dataset(a, "val1", batch=1024, lookback=L)).cache()}
    model, opt = LC.build(name, var, arr["X_all"].shape[1])
    model.compile(optimizer=opt, loss=masked_sparse_ce)
    curve = {"step": [], "train_running": [], **{f"{k}_{m}": [] for k in ys for m in ("loss", "dir_auc", "primary")}}
    keep, best_loss, best_step, step = {}, np.inf, 0, 0
    t0 = time.time()
    it = iter(ds_tr)
    while True:
        losses = [float(model.train_on_batch(*next(it))) for _ in range(EVAL_EVERY)]
        step += EVAL_EVERY
        curve["step"].append(step)
        curve["train_running"].append(float(np.mean(losses)))
        for k, d in ds_ev.items():
            lg = model.predict(d, verbose=0)
            curve[f"{k}_loss"].append(LC.masked_ce(lg, ys[k]))
            curve[f"{k}_dir_auc"].append(LC.dir_auc(LC.sm(lg), ys[k]))
            curve[f"{k}_primary"].append(float(ex.primary(lg, ys[k], pn)))
            if k == "val1" and curve["val1_loss"][-1] < best_loss:
                best_loss, best_step = curve["val1_loss"][-1], step
                keep[step] = lg.astype(np.float32)
        if step - best_step >= P_MAX * SPE:
            reason = f"连续 {P_MAX} 个 epoch 没有创新低"
            break
        if step >= CAP_EPOCHS * SPE:
            reason = f"到了 {CAP_EPOCHS} 个 epoch 的安全上限"
            break
    sel = {}
    for P in range(1, P_MAX + 1):
        stop, b = select(curve["step"], curve["val1_loss"], P)
        sel[str(P)] = {"stop_step": stop, "best_step": curve["step"][b], "val1_primary": curve["val1_primary"][b]}
    need = sorted({v["best_step"] for v in sel.values()})
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f.with_suffix(".npz"), **{f"step{s}": keep[s] for s in need})
    rec = {"model": name, "var": var, "seed": seed, "lookback": L, "steps_per_epoch": SPE, "eval_every": EVAL_EVERY,
           "p_max": P_MAX, "cap_epochs": CAP_EPOCHS, "stop_reason": reason, "ran_steps": step,
           "params": int(model.count_params()), "seconds": time.time() - t0, "select": sel, "curve": curve}
    json.dump(rec, open(f, "w"))
    s5 = sel[str(min(5, P_MAX))]
    print(f"[{name}:{var}] seed {seed}: 跑了 {step / SPE:.1f} 个 epoch（{reason}）；P = 5 时停在 "
          f"{(s5['stop_step'] or step) / SPE:.1f}、选中 {s5['best_step'] / SPE:.1f}，主要指标 {s5['val1_primary']:.4f} "
          f"（{rec['seconds']:.0f}s）", flush=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--seed", type=int, required=True)
    pa.add_argument("--jobs", required=True)
    args = pa.parse_args()
    arr, _ = ex.load()
    pn = naive_probs(arr["y_train"])
    for job in args.jobs.split(","):
        name, var = job.split(":")
        run(arr, pn, name, var, args.seed)
    print(f"seed {args.seed}: all done", flush=True)


if __name__ == "__main__":
    main()
