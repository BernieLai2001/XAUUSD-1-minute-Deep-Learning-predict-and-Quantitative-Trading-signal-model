#!/bin/bash
# 两个任务都跑完后运行：把结果打包成 m6_results.zip（在 OnDemand 里下载）
cd "$(dirname "$0")"
for m in logreg lgbm conv1d lstm; do n=$(ls runs_m6/$m/seed*.json 2>/dev/null | wc -l); echo "$m：完成 $n 个"; done
zip -qr m6_results.zip runs_m6 -x "runs_m6/*/*.h5" "runs_m6/*/*.txt"
zip -qr m6_results.zip logs/m6_*.log
ls -lh m6_results.zip
