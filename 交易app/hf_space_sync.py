# 把公开版 app（Hugging Face Space）需要的文件从仓库原样复制到 交易app/hf_space/，并核对和仓库里是同一份
#   复制：预测代码 live/cbl_numpy.py、live/features_live.py；gold_dl 的 config/timeutil/macro；3 个种子的权重；
#         训练集的长尾和标准化参数；宏观数据（FRED，公开）
#   不复制：任何 Databento 数据（授权不允许公开）、任何 key 文件
#   用法：python3 交易app/hf_space_sync.py；app.py、predictor.py、README.md、requirements.txt 是手写的，不会被覆盖
import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "交易app" / "hf_space"
BUILD = ROOT / "数据构建" / "gold_build_long"
COPY = [(ROOT / "live" / "cbl_numpy.py", "live/cbl_numpy.py"),
        (ROOT / "live" / "features_live.py", "live/features_live.py"),
        (ROOT / "src" / "gold_dl" / "config.py", "src/gold_dl/config.py"),
        (ROOT / "src" / "gold_dl" / "timeutil.py", "src/gold_dl/timeutil.py"),
        (ROOT / "src" / "gold_dl" / "macro.py", "src/gold_dl/macro.py"),
        (BUILD / "features" / "scaler_params.csv", "params/features/scaler_params.csv"),
        (BUILD / "features" / "tail_transform_params.csv", "params/features/tail_transform_params.csv")]
COPY += [(ROOT / "live" / "model" / f"seed{s}.{e}", f"live/model/seed{s}.{e}")
         for s in (42, 43, 44) for e in ("weights.npz", "keras", "json")]
COPY += [(f, f"macro/{f.name}") for f in sorted((ROOT / "live" / "macro").glob("*.csv"))]   # 实盘时已用 FRED 更新过的
assert len(COPY) == 7 + 9 + 8, len(COPY)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]


for src, rel in COPY:
    out = DST / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, out)
    assert sha(src) == sha(out)
(DST / "src" / "gold_dl" / "__init__.py").write_text("")
(DST / "config.yaml").write_text("# 只给 gold_dl.timeutil 用：特征里的本地时间 = UTC（与 4 年训练数据相同）\ndata:\n  time_zone: UTC\n")
with open(DST / "CODE_VERSION.txt", "w") as fh:
    for src, rel in COPY[:5]:
        fh.write(f"{rel}  sha256[:12]={sha(src)}\n")
print(f"复制了 {len(COPY)} 个文件到 {DST}")
print((DST / "CODE_VERSION.txt").read_text())
