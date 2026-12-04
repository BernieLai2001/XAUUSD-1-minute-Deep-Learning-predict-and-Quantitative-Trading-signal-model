# M5：Kronos + 自己的输出层，用和 M4 基准完全相同的评估流程（val1 早停、校准、选 θ；val2 报告；3 个种子）
#   python scripts/7_models/run_kronos.py --init pretrained --train-layers 0      # 冻结 Kronos，只训练输出层
#   python scripts/7_models/run_kronos.py --init random     --train-layers 0      # 同样结构、随机初始化（预训练有没有用）
#   python scripts/7_models/run_kronos.py --init pretrained --train-layers 2      # 部分微调：再训练最后 2 层
#   --smoke：只取 4096 个训练样本、训练 1 个 epoch、1 个种子，结果写到 results/m5_smoke/，只检查代码能跑通
# 需要：model_data/model_arrays.npz、trade_outcomes.npz、kronos_ohlcv.npz（scripts/5_export/export_kronos_ohlcv.py），
#   third_party/Kronos（git clone https://github.com/shiyu-coder/Kronos.git），PyTorch、einops、huggingface_hub、safetensors
# 结果：results/m5/<名字>/seed<种子>/{metrics.json, predictions.npz, trades_val2.csv, history.json}，每次运行一行 results/m5/runs.jsonl
#   名字 = kronos_<大小>_<pt|rand>_<frozen|last{k}|full>，例如 kronos_small_pt_frozen
# 分词结果缓存在 model_data/kronos_tokens_*.npz；测试集不分词、不读
import argparse
import json
import time

import numpy as np
import torch

from gold_dl import experiment as ex
from gold_dl.config import CFG, path
from gold_dl.evaluation import head_logloss, naive_probs, softmax
from gold_dl.labels import HEADS
from gold_dl.models import kronos_head as K

ap = argparse.ArgumentParser()
ap.add_argument("--size", default="small", choices=list(K.SIZES))
ap.add_argument("--init", required=True, choices=["pretrained", "random"])
ap.add_argument("--train-layers", default="0", help="0 = 冻结主干；k = 再训练最后 k 层；all = 整个主干")
ap.add_argument("--lookback", type=int, default=CFG["pipeline"]["lookback"], help="回看分钟数；Kronos 最多 512")
ap.add_argument("--trunk-lr", type=float, default=1e-4, help="主干要训练的层的学习率（两种初始化相同）；输出层用 config 的 learning_rate")
ap.add_argument("--dropout", type=float, default=0.0, help="输出层前的 dropout")
ap.add_argument("--seeds", type=int, nargs="*", default=CFG["training"]["seeds"])
ap.add_argument("--tag", default="")
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()

L = args.lookback
assert L <= 512
mode = {"0": "frozen", "all": "full"}.get(args.train_layers, f"last{args.train_layers}")
name = f"kronos_{args.size}_{'pt' if args.init == 'pretrained' else 'rand'}_{mode}" + (f"_L{L}" if L != 60 else "") + args.tag
ex.OUT = path("results", "m5_smoke" if args.smoke else "m5")

arr, days = ex.load()
if L > CFG["pipeline"]["lookback"]:   # 窗口更长时，去掉窗口跨段（seg_id 不同）的样本
    for s in ["train", "val"]:
        e = arr[f"end_{s}"]
        ok = (e >= L - 1) & (arr["seg_id"][np.maximum(e - L + 1, 0)] == arr["seg_id"][e])
        print(f"lookback {L}: dropping {(~ok).sum()} {s} samples whose window crosses a segment boundary")
        arr[f"end_{s}"], arr[f"y_{s}"] = e[ok], arr[f"y_{s}"][ok]
        if s == "val":
            arr["val_half1"] = arr["val_half1"][ok]
    arr["end_val1"], arr["y_val1"] = arr["end_val"][arr["val_half1"]], arr["y_val"][arr["val_half1"]]
if args.smoke:
    keep = np.sort(np.random.default_rng(0).choice(len(arr["end_train"]), 4096, replace=False))
    arr["end_train"], arr["y_train_sub"] = arr["end_train"][keep], arr["y_train"][keep]
y_train = arr.get("y_train_sub", arr["y_train"])

dev, HW = K.device()
print("hardware:", HW, "| model:", name, flush=True)
ohlcva, stamp = K.load_ohlcv(arr)
toks = K.tokenize(args.size, ohlcva, {"train": arr["end_train"], "val": arr["end_val"]}, L, dev)
d_tr = K.Data(toks["train"], stamp, arr["end_train"], y_train, L, dev)
d_val = K.Data(toks["val"], stamp, arr["end_val"], arr["y_val"], L, dev)
h1 = np.flatnonzero(arr["val_half1"])
d_v1 = K.Data((toks["val"][0][h1], toks["val"][1][h1]), stamp, arr["end_val"][h1], arr["y_val"][h1], L, dev)
p_naive = naive_probs(arr["y_train"])

for seed in args.seeds[:1] if args.smoke else args.seeds:
    out_dir = ex.OUT / name / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model = K.KronosHead(K.load_trunk(args.size, args.init, seed), args.train_layers, dropout=args.dropout)
    torch.manual_seed(seed)
    model.out.reset_parameters()   # 输出层的初始化只由种子决定
    hist, info = K.train(model, d_tr, d_v1, seed, dev, args.trunk_lr, max_epochs=1 if args.smoke else None)
    train_s = time.time() - t0
    json.dump(hist, open(out_dir / "history.json", "w"), indent=1)
    lv = K.predict_logits(model, d_val, dev)
    lv1, yv1 = lv[arr["val_half1"]], arr["y_val1"]
    p1 = softmax(lv1)
    meta = {"size": args.size, "init": args.init, "train_layers": args.train_layers, "lookback": L,
            "trunk_lr": args.trunk_lr if args.train_layers != "0" else None, "dropout": args.dropout,
            "kronos_model": K.SIZES[args.size][0], "tokenizer": K.SIZES[args.size][1]}
    ex.log_run({"model": name, "stage": "final", "input": f"ohlcv_window{L}", "params": meta, "seed": seed, "hardware": HW,
                "val1_logloss": {h: head_logloss(p1[yv1[:, j] >= 0, j], yv1[yv1[:, j] >= 0, j]) for j, h in enumerate(HEADS)},
                "val1_primary": ex.primary(lv1, yv1, p_naive), **info, "time_s": train_s})
    ex.evaluate_final(name, seed, lv, arr, extra={**info, **meta, "train_seconds": train_s, "hardware": HW})
