# M5 第 8 步（提高参数量）在 H200 上运行

包里只有**训练集和 val1**（`data/arrays_train_val1.npz`），没有 val2、测试集 A/B，也没有任何 key 文件。

## 1. 上传（在你自己的 Mac 终端里）
```bash
scp ~/Desktop/M5_step8_h200.zip lai.kaiy@login.explorer.northeastern.edu:~/
```
登录后解压：
```bash
cd ~ && unzip -q M5_step8_h200.zip && cd M5_step8_h200
```

## 2. 建环境（只做一次，在计算节点上做，不要在登录节点上装）
```bash
srun --partition=gpu --gres=gpu:h200:1 --cpus-per-task=4 --mem=16G --time=01:00:00 --pty /bin/bash
cd ~/M5_step8_h200 && bash setup_env.sh
```

## 3. 试跑（同一个计算节点里，约 2 分钟）
```bash
source ~/m5env/bin/activate && bash smoke_test.sh
```
要看到两件事：`GPU:` 后面列出了 GPU；两个"最大差"都很小（< 0.001）。然后 `exit` 退出计算节点。

## 4. 正式提交
```bash
cd ~/M5_step8_h200 && sbatch step8.sbatch
```
- 一共 30 次（10 个设置 × 3 个种子），1 张 H200 上同时跑 8 个
- 看进度：`squeue -u lai.kaiy`；`tail logs/slurm-*.out`
- 如果 8 小时没跑完被停掉：再 `sbatch step8.sbatch` 一次，跑完的会自动跳过

## 5. 跑完后传回来（在你自己的 Mac 终端里）
```bash
scp -r lai.kaiy@login.explorer.northeastern.edu:~/M5_step8_h200/runs ~/Desktop/M5_step8_h200/
scp -r lai.kaiy@login.explorer.northeastern.edu:~/M5_step8_h200/logs ~/Desktop/M5_step8_h200/
```
然后告诉我，我来出结果表、图和 learning curve。
