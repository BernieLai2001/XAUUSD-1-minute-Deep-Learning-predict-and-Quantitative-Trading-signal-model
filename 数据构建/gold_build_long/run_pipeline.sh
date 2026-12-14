#!/bin/bash
# 加长训练集：用项目自己的流水线处理 2022-11-28 起的全部 MBP-1，输出都写在这个文件夹（项目原来的输出不动）
set -e
export GOLD_DL_ROOT=~/Desktop/gold_build_long PYTHONPATH=~/Desktop/project/src
P=/opt/anaconda3/bin/python; S=~/Desktop/project/scripts; L=$GOLD_DL_ROOT/logs
step() { echo "== $1 开始 $(date +%H:%M:%S)"; $P -u $S/$1.py > $L/$(basename $1).log 2>&1; echo "== $1 结束 $(date +%H:%M:%S)"; }
step 2_aggregate/process_gc_mbp1
step 2_aggregate/fix_gc_delta
# 下面 6 个互相独立，同时跑 3 个
for g in "build_gc_trades_1min build_gc_quote_1min build_gc_book_1min" "build_gc_spread_tw_1min build_gc_depth_1min build_gc_ofi_1min"; do
  pids=(); for s in $g; do step 2_aggregate/$s & pids+=($!); done; for p in "${pids[@]}"; do wait $p; done
done
step 3_features/build_features
step 4_labels/make_labels
step 4_labels/save_default_labels
step 3_features/transform_tail_features
step 3_features/standardize_features
step 5_export/export_model_arrays
echo "全部结束 $(date)"
