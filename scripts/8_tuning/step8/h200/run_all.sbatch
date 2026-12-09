#!/bin/bash
#SBATCH --job-name=m5-step8
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm-%j.out
# 一个任务做完全部：① 第一次运行时建 Python 环境 ② 试跑 300 步核对 ③ 正式跑 30 次（同时 8 个）
set -e
cd "$SLURM_SUBMIT_DIR"
if [ ! -f ~/m5env/bin/activate ]; then
    echo "== 建环境 $(date)"
    module load python/3.10 2>/dev/null || module load anaconda3 2>/dev/null || true
    python3 -m venv ~/m5env
    source ~/m5env/bin/activate
    pip install -q --upgrade pip
    pip install -q "tensorflow[and-cuda]==2.16.2" keras==3.12.1 numpy==1.26.4 pandas==2.3.3 scipy==1.15.3 scikit-learn==1.7.2 PyYAML==6.0.2
fi
source ~/m5env/bin/activate
python -c "import tensorflow as tf, keras; print('TF', tf.__version__, 'Keras', keras.__version__)"
echo "== 试跑 $(date)"
bash smoke_test.sh
python -c "import tensorflow as tf, sys; sys.exit(0 if tf.config.list_physical_devices('GPU') else '没有找到 GPU，停止')"
echo "== 正式跑 $(date)"
N=8 bash run_step8.sh
