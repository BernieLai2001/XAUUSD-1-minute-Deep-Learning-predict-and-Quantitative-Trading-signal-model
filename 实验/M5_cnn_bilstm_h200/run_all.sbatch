#!/bin/bash
#SBATCH --job-name=cnn-bilstm
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm-%j.out
# 一个任务做完全部：① 试跑核对 ② 正式跑 111 次（同时 N 个）；8 小时到了没跑完的，再提交一次会接着跑（跑完的自动跳过）
set -e
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
source ~/m5env/bin/activate
python -c "import tensorflow as tf, keras; print('TF', tf.__version__, 'Keras', keras.__version__)"
python -c "import tensorflow as tf, sys; sys.exit(0 if tf.config.list_physical_devices('GPU') else '没有找到 GPU，停止')"
if [ ! -d smoke ]; then echo "== 试跑 $(date)"; bash smoke_test.sh; fi
echo "== 正式跑 $(date)"
N=${N:-5} bash run_cbl.sh
