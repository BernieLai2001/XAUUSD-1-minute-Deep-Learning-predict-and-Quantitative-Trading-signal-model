#!/bin/bash
# 试跑（约 2 分钟）：确认能用 GPU，并且 300 步的 val1 loss 和本机第 1 步一致（GPU 会有很小的差别，差 < 0.001 算正常）
cd "$(dirname "$0")"
python -c "import tensorflow as tf; print('GPU:', tf.config.list_physical_devices('GPU'))"
STEP8_OUT=smoke CAP_STEPS=300 python -u step8.py --seed 42 --jobs mlp:h64,conv1d:f64
python - <<'P'
import json
ref = {"mlp_h64": [1.046669, 1.032066, 1.023546], "conv1d_f64": [1.039166, 1.03425, 1.030081]}   # 本机第 1 步，种子 42
for k, r in ref.items():
    v = json.load(open(f"smoke/{k}/seed42.json"))["curve"]["val1_loss"]
    print(k, "H200:", [round(x, 6) for x in v], "本机:", r, "最大差", round(max(abs(a - b) for a, b in zip(v, r)), 6))
P
