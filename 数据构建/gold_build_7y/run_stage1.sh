#!/bin/bash
# 第 1 阶段：只把全部 MBP-1 汇总成 1 分钟数据（GC_processed），不用训练集划分
set -e
export GOLD_DL_ROOT=~/Desktop/gold_build_7y PYTHONPATH=~/Desktop/project/src
P=/opt/anaconda3/bin/python; S=~/Desktop/project/scripts; L=$GOLD_DL_ROOT/logs
step() { echo "== $1 开始 $(date +%H:%M:%S)"; $P -u $S/$1.py > $L/$(basename $1).log 2>&1; echo "== $1 结束 $(date +%H:%M:%S)"; }
step 2_aggregate/process_gc_mbp1
step 2_aggregate/fix_gc_delta
for g in "build_gc_trades_1min build_gc_quote_1min build_gc_book_1min" "build_gc_spread_tw_1min build_gc_depth_1min build_gc_ofi_1min"; do
  pids=(); for s in $g; do step 2_aggregate/$s & pids+=($!); done; for p in "${pids[@]}"; do wait $p; done
done
echo "第 1 阶段全部结束 $(date)"
