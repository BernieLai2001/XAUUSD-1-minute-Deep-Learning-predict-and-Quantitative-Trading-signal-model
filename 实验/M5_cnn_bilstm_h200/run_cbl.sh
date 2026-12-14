#!/bin/bash
# 在一张 H200 上同时跑 N 个训练进程（默认 5 个），按 jobs.txt 的顺序（大模型在最后）；跑完的会自动跳过，可以重复提交接着跑
cd "$(dirname "$0")"
N=${N:-5}
mkdir -p logs
echo "开始 $(date)  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  并行 $N"
cat jobs.txt | xargs -P "$N" -L 1 bash -c 'python -u cbl.py --seed $0 --jobs $1 > logs/${1/:/_}_seed$0.log 2>&1; echo "$1 种子 $0 结束（退出码 $?）$(date +%H:%M:%S)"'
echo "全部结束 $(date)"
