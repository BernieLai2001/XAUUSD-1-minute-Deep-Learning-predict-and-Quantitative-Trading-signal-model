#!/bin/bash
#SBATCH --job-name=m6-deep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/m6-gpu-%j.out
# M6 测试集评估的深度基准：Conv1D、单层 LSTM 各 3 个种子（在 4 年数据上用 M5 选定的设置重新训练，再预测验证集和测试集）
# ① 试跑（20 万个训练样本、3 次评估），确认能跑通、能存 ② 6 个进程同时跑；没跑完的再提交一次会接着跑（跑完的自动跳过）
set -e
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
source ~/m5env/bin/activate
python -c "import tensorflow as tf, sys; print('TF', tf.__version__); sys.exit(0 if tf.config.list_physical_devices('GPU') else '没有找到 GPU，停止')"
echo "== 试跑 $(date)"
rm -rf smoke_m6
python -u m6_baselines.py --smoke --models conv1d,lstm --seeds 42
rm -rf smoke_m6
echo "== 正式跑 $(date)"
for m in conv1d lstm; do for s in 42 43 44; do
  python -u m6_baselines.py --models $m --seeds $s > logs/m6_${m}_seed$s.log 2>&1 &
done; done
wait
grep -h "val1 主要指标" logs/m6_conv1d_seed*.log logs/m6_lstm_seed*.log
echo "== 结束 $(date)"
