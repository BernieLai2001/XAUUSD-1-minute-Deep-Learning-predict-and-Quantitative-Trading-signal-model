#!/bin/bash
# 只需要做一次：在 cluster 上建 Python 环境（和本机版本相同：TensorFlow 2.16.2、Keras 3.12.1）
module load python/3.10 2>/dev/null || module load anaconda3 2>/dev/null || true
python3 -m venv ~/m5env
source ~/m5env/bin/activate
pip install --upgrade pip
pip install "tensorflow[and-cuda]==2.16.2" keras==3.12.1 numpy==1.26.4 pandas==2.3.3 scipy==1.15.3 scikit-learn==1.7.2 PyYAML==6.0.2
python -c "import tensorflow as tf, keras; print(tf.__version__, keras.__version__)"
