# CNN-BiLSTM 调参（第 1–8 步），H200

- 数据：4 年 MBP-1（2022-11-28 → 2026-09-29，时间全部是 UTC），70:15:15；56 个特征（33 个 + 23 个宏观）
- `data/arrays_train_val1.npz` 只有训练集（895,730 个样本）和 val1（99,383 个，验证集按交易日的前一半）；val2、测试集不在包里
- 111 次训练 = 37 个设置 × 种子 42 / 43 / 44，见 `jobs.txt`（大模型在最后）
- 不含任何 key

## 运行（在 cluster 上）

先只跑试跑，看 H200 的速度：

```bash
sbatch --wrap="source ~/m5env/bin/activate && bash smoke_test.sh" --partition=gpu --gres=gpu:h200:1 --cpus-per-task=4 --mem=16G --time=00:30:00 --output=logs/smoke-%j.out
```

正式跑（同时 5 个；8 小时到了没跑完的，再提交一次会接着跑）：

```bash
sbatch run_all.sbatch
```

结果在 `runs/<步骤>_<设置>/seed<种子>.json`（learning curve、选中的步数、参数量、用时）和 `.npz`（选中那一步的 val1 预测）。
