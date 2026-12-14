#!/bin/bash
#SBATCH --job-name=m5-step8
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm-%j.out
# 第 8 步：1 张 H200，同时跑 8 个训练进程
source ~/m5env/bin/activate
cd "$SLURM_SUBMIT_DIR"
N=8 bash run_step8.sh
