#!/bin/bash
# 接着跑（会话中断时停在 depth / ofi / spread_tw 三个汇总程序）；前面已完成的步骤不重跑
set -e
export GOLD_DL_ROOT=~/Desktop/gold_build_long PYTHONPATH=~/Desktop/project/src
P=/opt/anaconda3/bin/python; S=~/Desktop/project/scripts; L=$GOLD_DL_ROOT/logs
step() { echo "== $1 开始 $(date +%H:%M:%S)"; $P -u $S/$1.py > $L/$(basename $1).log 2>&1; echo "== $1 结束 $(date +%H:%M:%S)"; }
pids=(); for s in build_gc_spread_tw_1min build_gc_depth_1min build_gc_ofi_1min; do step 2_aggregate/$s & pids+=($!); done; for p in "${pids[@]}"; do wait $p; done
# 特征、标签之后等新的 70:15:15 分界写进 config.yaml 再跑（run_after_split.sh）
echo "汇总全部结束 $(date)"
