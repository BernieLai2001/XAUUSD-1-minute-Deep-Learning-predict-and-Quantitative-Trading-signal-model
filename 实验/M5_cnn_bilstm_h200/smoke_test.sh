#!/bin/bash
# 试跑（几分钟）：确认能用 GPU、程序能跑通，并记下 H200 上每 100 步训练和每次 val1 评估各要多久
cd "$(dirname "$0")"
python -c "import tensorflow as tf; print('GPU:', tf.config.list_physical_devices('GPU'))"
rm -rf smoke
CBL_OUT=smoke CAP_STEPS=300 python -u cbl.py --seed 42 --jobs s0:default,s2:long7,s8:c128n3u1024d128
python - <<'P'
import json, glob
for f in sorted(glob.glob("smoke/*/seed42.json")):
    r = json.load(open(f))
    print(f.split("/")[1], f"{r['params']:,} 个参数", f"{r['ran_steps']} 步用了 {r['seconds']:.0f} 秒", "val1 loss", [round(x, 4) for x in r["curve"]["val1_loss"]])
P
