#!/bin/bash
#SBATCH --job-name=cbl-live
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/live-%j.out
# 实盘版 CNN-BiLSTM（50 个特征）：① 试跑 200 步，确认能保存、能核对 ② 3 个种子同时跑，跑完打包成 live_results.zip
set -e
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
source ~/m5env/bin/activate
python -c "import tensorflow as tf, sys; print('TF', tf.__version__); sys.exit(0 if tf.config.list_physical_devices('GPU') else '没有找到 GPU，停止')"
echo "== 试跑 $(date)"
rm -rf live_smoke
LIVE_OUT=live_smoke CAP_STEPS=200 python -u cbl_live.py --seed 42
ls -la live_smoke
echo "== 正式跑 $(date)"
for s in 42 43 44; do python -u cbl_live.py --seed $s > logs/live_seed$s.log 2>&1 & done
wait
grep -h "^seed" logs/live_seed*.log
zip -qr live_results.zip live logs/live_seed*.log
echo "全部结束 $(date)，结果在 live_results.zip"
