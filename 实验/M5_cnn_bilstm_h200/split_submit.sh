#!/bin/bash
# 加速：把还没跑完的分成 K 份，每份单独申请一张 H200 同时跑（每张卡同时 5 个）
# 用法：先 scancel 掉正在跑的任务，再运行  bash split_submit.sh  （默认 K=4）
cd "$(dirname "$0")"
K=${K:-4}
mkdir -p logs parts
rm -f parts/jobs_part*.txt
# 找出还没有结果文件的（每行：种子 步骤:设置）
while read -r seed job; do
  [ -f "runs/${job/:/_}/seed${seed}.json" ] || echo "$seed $job"
done < jobs.txt > parts/remaining.txt
n=$(wc -l < parts/remaining.txt)
echo "还没跑完的：$n 次，分成 $K 份"
# 轮流分配，这样最后的大模型也平均分到每张卡
awk -v K="$K" '{ print > ("parts/jobs_part" (NR-1)%K ".txt") }' parts/remaining.txt
for i in $(seq 0 $((K-1))); do
  f=parts/jobs_part$i.txt
  [ -s "$f" ] || continue
  sbatch --job-name=cbl-p$i --partition=gpu --gres=gpu:h200:1 --cpus-per-task=12 --mem=32G \
         --time=08:00:00 --output=logs/slurm-p$i-%j.out <<SB
#!/bin/bash
cd "$PWD"
source ~/m5env/bin/activate
echo "第 $i 份：\$(wc -l < $f) 次  开始 \$(date)  GPU: \$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cat $f | xargs -P 5 -L 1 bash -c 'python -u cbl.py --seed \$0 --jobs \$1 > logs/\${1/:/_}_seed\$0.log 2>&1; echo "\$1 种子 \$0 结束（退出码 \$?）\$(date +%H:%M:%S)"'
echo "第 $i 份全部结束 \$(date)"
SB
done
squeue -u "$USER"
