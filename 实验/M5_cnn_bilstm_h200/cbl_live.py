# 实盘版 CNN-BiLSTM：默认结构（M2 §5.2，和调参第 0 步完全相同），只是去掉 IBKR 算不出来的 6 个特征
#   去掉：delta_ratio_1/5/15（主动买卖量，要逐笔成交方向）、book_imb、ofi_depth_adj（要每次报价变化）、spread_atr
#   剩下 50 个特征（27 个 + 23 个宏观），训练集和 val1 与调参时相同；早停规则相同（连续 10 个 epoch 没有新低）
#   和 cbl.py 的区别：val1 loss 每创一次新低就记下当时的权重；结束后保存
#     live/seed<s>.weights.npz  每层权重（numpy，本机不用 TensorFlow 也能算）
#     live/seed<s>.keras        完整 Keras 模型（备用）
#     live/seed<s>.ref.npz      val1 前 2,000 个样本的输入窗口和 Keras 输出，用来核对本机 numpy 版算得一样
#     live/seed<s>.json         设置、特征名、val1 主要指标和方向 AUC、learning curve
#   用法：python cbl_live.py --seed 42
import argparse
import json
import os
import math
import time
from pathlib import Path

import numpy as np

import cbl  # 同目录：复用模型结构、评估函数和数据读取（会顺带设置好 GPU）
from cbl import DEFAULT, EVAL_SAMPLES, P_MAX, build, dir_auc, keras, make_dataset, masked_ce, masked_sparse_ce, \
    naive_probs, primary, sm, tf, xy

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("LIVE_OUT", HERE / "live"))   # 试跑时写到 live_smoke
DROP = ["delta_ratio_1", "delta_ratio_5", "delta_ratio_15", "book_imb", "ofi_depth_adj", "spread_atr"]
N_REF = 2000


def run(seed):
    f = OUT / f"seed{seed}.json"
    if f.exists():
        print(f"seed {seed} 已经跑过，跳过", flush=True)
        return
    arr = dict(np.load(HERE / "data" / "arrays_train_val1.npz", allow_pickle=False))
    names = [str(n) for n in arr["feature_names"]]
    assert all(d in names for d in DROP) and len(names) == 56
    keep_idx = [i for i, n in enumerate(names) if n not in DROP]
    feat = [names[i] for i in keep_idx]
    assert len(feat) == 50
    X = np.ascontiguousarray(arr["X_all"][:, keep_idx])
    pn = naive_probs(arr["y_train"])
    c = dict(DEFAULT)
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    end_tr, y_tr = arr["end_train"], arr["y_train"]
    ev_idx = np.sort(rng.choice(len(end_tr), 24000, replace=False))
    a = {"X_all": X, "end_train": end_tr, "y_train": y_tr, "end_trev": end_tr[ev_idx], "y_trev": y_tr[ev_idx],
         "end_val1": arr["end_val1"], "y_val1": arr["y_val1"]}
    ys = {"train": a["y_trev"], "val1": a["y_val1"]}
    B, L = c["batch"], c["L"]
    spe = math.ceil(len(end_tr) / B)
    every = EVAL_SAMPLES // B
    ds_tr = xy(make_dataset(a, "train", batch=B, lookback=L, seed=seed)).repeat()
    ds_ev = {"train": xy(make_dataset(a, "trev", batch=1024, lookback=L)).cache(),
             "val1": xy(make_dataset(a, "val1", batch=1024, lookback=L)).cache()}
    model = build(c, X.shape[1])
    model.compile(optimizer=keras.optimizers.Adam(c["lr"]), loss=masked_sparse_ce)
    curve = {"step": [], **{f"{k}_{m}": [] for k in ys for m in ("loss", "dir_auc", "primary")}}
    best_loss, best_step, best_w, best_lg, step = np.inf, 0, None, None, 0
    t0 = time.time()
    it = iter(ds_tr)
    while True:
        for _ in range(every):
            model.train_on_batch(*next(it))
        step += every
        curve["step"].append(step)
        for k, d in ds_ev.items():
            lg = model.predict(d, verbose=0)
            v = masked_ce(lg, ys[k]) if np.isfinite(lg).all() else float("nan")
            curve[f"{k}_loss"].append(v)
            curve[f"{k}_dir_auc"].append(dir_auc(sm(lg), ys[k]))
            curve[f"{k}_primary"].append(primary(lg, ys[k], pn))
            if k == "val1" and v < best_loss:
                best_loss, best_step = v, step
                best_w = [w.copy() for w in model.get_weights()]
                best_lg = lg.astype(np.float32)
        if step - best_step >= P_MAX * spe:
            reason = f"连续 {P_MAX} 个 epoch 没有创新低"
            break
        if step >= cbl.CAP_EPOCHS * spe or (cbl.CAP_STEPS and step >= cbl.CAP_STEPS):
            reason = f"到了安全上限（{step} 步）"
            break
    model.set_weights(best_w)
    OUT.mkdir(exist_ok=True)
    # 1) 每层权重：键 = 层序号 | 层名 | 权重在层里的序号 | 权重完整路径（双向 LSTM 的前向、后向各有一套同名权重，靠路径区分）
    wd = {}
    for li, layer in enumerate(model.layers):
        for wi, w in enumerate(layer.weights):
            wd[f"{li:02d}|{layer.name}|{wi}|{getattr(w, 'path', w.name).split(':')[0]}"] = np.asarray(w.numpy())
    assert len(wd) == len(model.weights)
    np.savez(OUT / f"seed{seed}.weights.npz", **wd)
    model.save(OUT / f"seed{seed}.keras")
    # 2) 核对用：val1 前 N_REF 个样本的输入窗口和 Keras 输出（logits）
    #    H200 默认开 TF32（低精度矩阵乘法），批次大小不同时结果差约 1e-3；核对前关掉，用完整的 float32 算
    #    容差 5e-3：能分开"计算精度噪声"（≈1e-3）和"窗口取错位置"（≥0.1）；最大差距写进日志和 json
    tf.config.experimental.enable_tensor_float_32_execution(False)
    ends = arr["end_val1"][:N_REF]
    win = np.stack([X[e - L + 1:e + 1] for e in ends]).astype(np.float32)
    ref = model.predict(win, batch_size=1024, verbose=0).astype(np.float32)
    lg_full = model.predict(ds_ev["val1"], verbose=0)
    d_best = float(np.abs(lg_full - best_lg).max())
    d_win = float(np.abs(ref - lg_full[:N_REF]).max())
    print(f"seed {seed} 核对：恢复权重 vs 最佳那一步 最大差 {d_best:.2e}；手动窗口 vs 数据管道 最大差 {d_win:.2e}", flush=True)
    assert d_best < 5e-3, f"恢复的权重和最佳那一步的预测对不上（最大差 {d_best:.3g}）"
    assert d_win < 5e-3, f"窗口取法和训练时的数据管道对不上（最大差 {d_win:.3g}）"
    np.savez(OUT / f"seed{seed}.ref.npz", windows=win, logits=ref, end=ends)
    np.save(OUT / f"seed{seed}.val1_logits.npy", lg_full.astype(np.float32))
    rec = {"seed": seed, "config": c, "features": feat, "dropped": DROP, "lookback": L,
           "layers": [{"name": l.name, "class": l.__class__.__name__} for l in model.layers],
           "params": int(sum(int(np.prod(w.shape)) for w in model.trainable_weights)),
           "steps_per_epoch": spe, "best_step": best_step, "best_epoch": best_step / spe, "ran_steps": step,
           "stop_reason": reason, "seconds": time.time() - t0,
           "val1_loss": best_loss, "val1_primary": primary(lg_full, arr["y_val1"], pn),
           "val1_dir_auc": dir_auc(sm(lg_full), arr["y_val1"]),
           "check_max_diff": {"restored_vs_best": d_best, "window_vs_pipeline": d_win}, "tf32_in_training": True,
           "tf": tf.__version__, "keras": keras.__version__,
           "device": [d.name for d in tf.config.list_physical_devices("GPU")], "curve": curve}
    json.dump(rec, open(f, "w"))
    print(f"seed {seed}: {rec['params']:,} 个参数，选中第 {rec['best_epoch']:.1f} 个 epoch（{reason}），"
          f"val1 主要指标 {rec['val1_primary']:.4f}，方向 AUC {rec['val1_dir_auc']:.4f}"
          f"（{rec['seconds'] / 60:.1f} 分钟）", flush=True)


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--seed", type=int, required=True)
    run(pa.parse_args().seed)
