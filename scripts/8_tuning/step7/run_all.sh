#!/bin/bash
T="$(cd "$(dirname "$0")/.." && pwd)"   # scripts/8_tuning
cd $T/step7
P=${PY:-python}
(OPENBLAS_NUM_THREADS=1 $P lr_data.py --vars r25,r50,r75 > log_lr.log 2>&1; echo "逻辑回归结束（退出码 $?）$(date +%H:%M)") &
($P lgbm_data.py --vars r25,r50,r75 > log_lgbm.log 2>&1; echo "LightGBM 结束（退出码 $?）$(date +%H:%M)") &
xargs -P 4 -L 1 /bin/bash -c 'OPENBLAS_NUM_THREADS=1 ${PY:-python} es_data.py --seed $0 --jobs $1 > "logs/es_${1//:/_}_$0.log" 2>&1; echo "深度 $1 种子 $0 结束（退出码 $?）$(date +%H:%M:%S)"' < jobs.txt
wait
echo "全部结束 $(date)"
