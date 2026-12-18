#!/bin/bash
#SBATCH --job-name=m6-tab
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/m6-cpu-%j.out
# M6 测试集评估的非深度基准：LightGBM（3 个种子，依次跑，每个 16 个线程）和逻辑回归（没有随机性，跑一次），两个进程同时跑
# 8 小时到了没跑完的，再提交一次会接着跑（跑完的自动跳过）
set -e
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
source ~/m5env/bin/activate
python -c "import lightgbm" 2>/dev/null || pip install lightgbm==4.6.0
echo "== 试跑 $(date)"
rm -rf smoke_m6
python -u m6_baselines.py --smoke --models lgbm --seeds 42 --threads 16
rm -rf smoke_m6
echo "== 正式跑 $(date)"
python -u m6_baselines.py --models lgbm --seeds 42,43,44 --threads 16 > logs/m6_lgbm.log 2>&1 &
python -u m6_baselines.py --models logreg > logs/m6_logreg.log 2>&1 &
wait
grep -h "val1 主要指标" logs/m6_lgbm.log logs/m6_logreg.log
echo "== 结束 $(date)"
