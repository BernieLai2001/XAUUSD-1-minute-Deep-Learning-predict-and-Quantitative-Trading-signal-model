# 下载原数据之前更早的 MBP-1（GC 主力合约），与 databento_gc_mbp1.py 相同的批量任务设置，只是时间范围和 key 不同
# 已下载（UTC，结束日不含）：
#   ① 2024-11-28 → 2025-09-28，10 个月，旧 key，估价 $32.61，存到 GC_mbp1/extra_10m（默认参数 = 这一次）
#   ② 2022-11-28 → 2024-11-28，2 年，新 key：
#      python scripts/1_download/databento_gc_mbp1_extra.py --key databento2_key.txt --start 2022-11-28 --end 2024-11-28 --max-usd 95 --out extra_2y
# 提交前再免费查一次价格：超过 --max-usd 就停下，不提交
# 任务 ID 记在 GC_mbp1/<out>/extra_job_id.txt：重新运行时沿用已提交的任务，不会重复扣费
import argparse, time
import databento as db
from gold_dl.config import CFG, path

ap = argparse.ArgumentParser()
ap.add_argument("--key", default=None, help="key 文件（相对 project 文件夹）；默认用 config 里的 databento_key")
ap.add_argument("--start", default="2024-11-28")
ap.add_argument("--end", default=CFG["data"]["start"])        # 2025-09-28（不含）
ap.add_argument("--max-usd", type=float, default=34.0)
ap.add_argument("--out", default="extra_10m")
a = ap.parse_args()

from gold_dl.config import ROOT
key = open(ROOT / a.key if a.key else path("databento_key")).read().strip()
client = db.Historical(key)
OUT = path("raw_mbp1", a.out)
OUT.mkdir(parents=True, exist_ok=True)
ID_FILE = OUT / "extra_job_id.txt"
KW = dict(dataset=CFG["data"]["dataset"], schema="mbp-1", symbols=CFG["data"]["symbol"], stype_in="continuous",
          start=a.start, end=a.end)

if ID_FILE.is_file():
    job_id = ID_FILE.read_text().strip()
else:
    cost = client.metadata.get_cost(**KW)
    print(f"估价 ${cost:.2f}（{a.start} → {a.end}）", flush=True)
    if cost > a.max_usd:
        raise SystemExit(f"估价 ${cost:.2f} 超过预算 ${a.max_usd:.2f}，不提交")
    job = client.batch.submit_job(**KW, encoding="dbn", compression="zstd", split_duration="month")
    job_id = job["id"]
    ID_FILE.write_text(job_id)
    print("submitted job", job_id, "cost", job.get("cost_usd"), flush=True)

while True:
    jobs = {j["id"]: j for j in client.batch.list_jobs(states="queued,processing,done,expired")}
    state = jobs.get(job_id, {}).get("state")
    print(time.strftime("%H:%M:%S"), "state:", state, "cost:", jobs.get(job_id, {}).get("cost_usd"), flush=True)
    if state == "done":
        break
    if state == "expired":
        raise SystemExit("job expired")
    time.sleep(60)

files = client.batch.download(job_id=job_id, output_dir=str(OUT))
print("downloaded", len(files), "files to", OUT, flush=True)
