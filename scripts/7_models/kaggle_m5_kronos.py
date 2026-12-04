# 在 Kaggle（T4 GPU、混合精度）上跑"预训练有没有用"：同样结构的 Kronos-small，预训练权重 vs 随机初始化，各 3 个种子
# Kaggle Notebook（GPU T4，打开 Internet，私有数据集里加上 model_arrays.npz、trade_outcomes.npz、kronos_ohlcv.npz）里依次运行：
#   !git clone --depth 1 https://github.com/BernieLai2001/XAUUSD-1-minute-Deep-Learning-predict-and-Quantitative-Trading-signal-model.git project
#   !pip install -q -e project --no-deps && pip install -q einops==0.8.1 safetensors
#   !cd project && python scripts/7_models/kaggle_m5_kronos.py            # 默认：冻结 + 最后 2 层，两种初始化
#   !cd project && python scripts/7_models/kaggle_m5_kronos.py --runs pretrained:0 random:0   # 只跑冻结
# 做的事：链接数据 → clone Kronos 代码到 third_party/Kronos → 按顺序跑 run_kronos.py → 结果打包成 /kaggle/working/m5_kronos_results.zip
#   下载后解压到本地项目根目录即可（results/m5/...）
import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="*", default=["pretrained:0", "random:0", "pretrained:2", "random:2"], help="初始化:train_layers")
args = ap.parse_args()

ROOT = Path(__file__).resolve().parents[2]
for f in ["model_arrays.npz", "trade_outcomes.npz", "kronos_ohlcv.npz"]:
    hits = sorted(Path("/kaggle/input").rglob(f))
    if not hits:
        sys.exit(f"在 /kaggle/input 下找不到 {f}：请把它加进私有数据集")
    dst = ROOT / "model_data" / f
    dst.parent.mkdir(exist_ok=True)
    if not dst.exists():
        dst.symlink_to(hits[0])
    print("using", hits[0])
if not (ROOT / "third_party" / "Kronos" / "model").is_dir():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/shiyu-coder/Kronos.git", str(ROOT / "third_party" / "Kronos")], check=True)

logs = []
for r in args.runs:
    init, tl = r.split(":")
    cmd = [sys.executable, "scripts/7_models/run_kronos.py", "--init", init, "--train-layers", tl]
    log = ROOT / f"kaggle_kronos_{init}_{tl}.log"
    logs.append(log)
    print(">>", " ".join(cmd), flush=True)
    with open(log, "w") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc:   # 出错时把日志最后 40 行直接打印出来
        print("\n".join(open(log).read().splitlines()[-40:]))
        sys.exit(f"{r} 出错（退出码 {rc}），完整日志：{log}")
    print("\n".join(l for l in open(log).read().splitlines() if l.startswith("[kronos")), flush=True)

out = Path("/kaggle/working/m5_kronos_results.zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in (ROOT / "results" / "m5").rglob("*"):
        if p.is_file():
            z.write(p, p.relative_to(ROOT))
    for log in logs:
        z.write(log, f"results/m5/logs/{log.name}")
print("结果已打包：", out)
