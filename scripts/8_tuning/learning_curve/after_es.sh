#!/bin/bash
T="$(cd "$(dirname "$0")/.." && pwd)"   # scripts/8_tuning
# 深度模型的早停重跑（es_runs.py）全部结束后自动开始：
#   1) LightGBM 按"连续 500 棵"跑 learning curve（lgbm_lc.py，6 个线程，和原来一样）
#   2) 同一个模型的几条线补跑到一样长（es_extend_plan.py 排任务，lc_runs.py 跑，同时最多 4 个：内存不够，6 个时大部分时间在等内存）
L=$T/learning_curve
PY=${PY:-python}
cd $L || exit 1
until ! pgrep -f "es_run[s].py" >/dev/null; do sleep 30; done
echo "早停重跑全部结束 $(date)"
OPENBLAS_NUM_THREADS=1 nohup $PY lgbm_lc.py --vars cur,m15,l7 --seeds 42,43,44 > log_lgbm_lc.log 2>&1 &
LGB=$!
${PY:-python} es_extend_plan.py > ext_jobs.txt || exit 1
cat ext_jobs.txt
xargs -P 4 -L 1 /bin/bash -c 'OPENBLAS_NUM_THREADS=1 '"$PY"' lc_runs.py --seed $0 --jobs $1 --out runs_es_ext > "log_ext_${1//:/_}_$0.log" 2>&1; echo "补跑 $1 种子 $0 结束（退出码 $?）$(date +%H:%M:%S)"' < ext_jobs.txt
echo "补跑全部结束 $(date)"
wait $LGB
echo "LightGBM 结束（退出码 $?）$(date)"
