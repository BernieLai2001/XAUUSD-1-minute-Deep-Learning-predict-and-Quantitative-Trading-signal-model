#!/bin/bash
# 新 70:15:15 分界 + 宏观特征：从特征开始重跑（聚合结果 GC_processed 不变）
set -e
export GOLD_DL_ROOT=~/Desktop/gold_build_long PYTHONPATH=~/Desktop/project/src
P=/opt/anaconda3/bin/python; S=~/Desktop/project/scripts; L=$GOLD_DL_ROOT/logs
step() { echo "== $1 开始 $(date +%H:%M:%S)"; $P -u $S/$1.py > $L/$(basename $1).log 2>&1; echo "== $1 结束 $(date +%H:%M:%S)"; }
step 2_aggregate/fix_gc_delta
step 3_features/build_features
step 4_labels/make_labels
step 4_labels/save_default_labels
step 3_features/transform_tail_features
step 3_features/standardize_features
step 5_export/export_model_arrays
echo "全部结束 $(date)"
