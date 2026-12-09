#!/bin/bash
T="$(cd "$(dirname "$0")/.." && pwd)"   # scripts/8_tuning
cd $T/step6
P=${PY:-python}
(OPENBLAS_NUM_THREADS=1 $P lr_reg.py --vars full,c0003,c003,c01 > log_lr.log 2>&1; echo "逻辑回归结束 $(date +%H:%M)") &
($P lgbm_reg.py --vars ff05,ff09,bf03,bf08,l2_0,l2_100 > log_lgbm.log 2>&1; echo "LightGBM 结束（退出码 $?）$(date +%H:%M)") &
xargs -P 4 -L 1 /bin/bash -c 'OPENBLAS_NUM_THREADS=1 ${PY:-python} es_reg.py --seed $0 --jobs $1 > "logs/es_${1//:/_}_$0.log" 2>&1; echo "深度 $1 种子 $0 结束（退出码 $?）$(date +%H:%M:%S)"' < jobs.txt
wait
echo "全部结束 $(date)"
