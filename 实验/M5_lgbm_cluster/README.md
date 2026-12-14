# LightGBM 最佳设置（4 年数据），在 cluster 的 CPU 上跑

放进 cluster 上已有的 `~/M5_cnn_bilstm_h200`（用里面的 data、src、config.yaml 和 ~/m5env），不含任何 key。

1. 上传：在浏览器打开 https://ood.explorer.northeastern.edu → Files → 进入 M5_cnn_bilstm_h200 → Upload，选 ~/Desktop/M5_lgbm_cluster.zip
2. 提交（OnDemand 的 Clusters → Shell）：`cd ~/M5_cnn_bilstm_h200 && unzip -o M5_lgbm_cluster.zip && sbatch lgbm.sbatch`
3. 看进度：`squeue -u $USER`；`tail logs/lgbm_default.log logs/lgbm_best.log`
4. 跑完后在 Shell 里：`cd ~/M5_cnn_bilstm_h200 && zip -qr lgbm_results.zip runs_lgbm logs/lgbm_*`，再在 Files 里下载 lgbm_results.zip
