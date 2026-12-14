#!/bin/bash
#SBATCH --job-name=lgbm-best
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/lgbm-%j.out
# LightGBM 最佳设置 vs M4 默认（各 3 个种子），只用 CPU；default 和 best 两个进程同时跑，每个 16 个线程
# 8 小时到了没跑完的，再提交一次会接着跑（跑完的自动跳过）
set -e
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
source ~/m5env/bin/activate
python -c "import lightgbm" 2>/dev/null || pip install lightgbm==4.6.0
echo "== 试跑 $(date)"
python -u lgbm_best.py --smoke --threads 16
rm -rf smoke_lgbm
echo "== 正式跑 $(date)"
python -u lgbm_best.py --vars default --threads 16 > logs/lgbm_default.log 2>&1 &
python -u lgbm_best.py --vars best --threads 16 > logs/lgbm_best.log 2>&1 &
wait
echo "== 全部结束 $(date)"
tail -n 3 logs/lgbm_default.log logs/lgbm_best.log
