# 实盘流程（只显示、不下单）：每分钟 ① 从 IB Gateway 拉 GC 1 分钟 K 线 ② 算 50 个特征 ③ 3 个种子的 CNN-BiLSTM 预测
#   ④ 通过本机网页 http://127.0.0.1:8777 给交易界面显示
#   连接：只读（readonly=True），程序里没有任何下单代码
#   行情：默认延迟行情（--delayed，约 10 分钟）；订阅实时行情以后去掉 --delayed
#   主力合约：最近 3 个 GC 合约里，前一天成交量最大的那个（和训练数据 GC.v.0 按成交量选主力一致）
#   宏观：启动时从 FRED 更新 4 个日数据（DGS2/5/10、GVZCLS）；CPI 和国债占 GDP 用训练时的首次公布值文件，过期会提示
#   用法：python run_live.py --delayed      然后用浏览器打开 http://127.0.0.1:8777（实时页 live.html；演示页 index.html）
import argparse
import json
import shutil
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import features_live as fl  # noqa: E402
from sim import Sim  # noqa: E402

APP = ROOT / "交易app" / "gold_app"
MACRO = HERE / "macro"
LOG = HERE / "logs"
SIM = Sim(HERE / "sim_state.json")      # 本地模拟账户（只在本机记账，不发单给盈透）
HEADS = [("long", 15), ("long", 30), ("long", 60), ("short", 15), ("short", 30), ("short", 60)]
STATE = {"status": "starting", "message": "启动中", "bars": [], "probs": None, "updated": None}
LOCK = threading.Lock()


def set_state(**kw):
    with LOCK:
        STATE.update(kw)


# ---------------- 宏观数据 ----------------
def update_macro():
    """复制训练时的宏观文件，再用 FRED 把 4 个日数据更新到最新；返回提示"""
    MACRO.mkdir(exist_ok=True)
    for f in (fl.BUILD / "macro").glob("*.csv"):
        if not (MACRO / f.name).exists():
            shutil.copy(f, MACRO / f.name)
    notes = []
    key_file = ROOT / "fred_key.txt"
    if not key_file.exists():
        return ["没有 fred_key.txt，宏观日数据没有更新"]
    key = key_file.read_text().strip()
    for s in ["DGS2", "DGS5", "DGS10", "GVZCLS"]:
        try:
            q = urllib.parse.urlencode({"series_id": s, "api_key": key, "file_type": "json",
                                        "observation_start": "2022-01-01"})
            with urllib.request.urlopen(f"https://api.stlouisfed.org/fred/series/observations?{q}", timeout=20) as r:
                obs = json.load(r)["observations"]
            df = pd.DataFrame(obs)[["date", "value"]].rename(columns={"value": s})
            old = pd.read_csv(MACRO / f"{s}.csv", dtype=str)
            new = pd.concat([old[old["date"] < df["date"].min()], df]).drop_duplicates("date", keep="last")
            new.to_csv(MACRO / f"{s}.csv", index=False)
            notes.append(f"{s} 更新到 {new['date'].iloc[-1]}")
        except Exception as e:  # 网络问题时沿用旧文件
            notes.append(f"{s} 更新失败（{type(e).__name__}），沿用旧数据")
    for s, max_age in [("CPIAUCSL", 45), ("GFDEGDQ188S", 200)]:
        last = pd.read_csv(MACRO / f"{s}_first_release.csv", parse_dates=["release_date"])["release_date"].max()
        age = (pd.Timestamp.now() - last).days
        if age > max_age:
            notes.append(f"{s} 最近一次公布是 {last.date()}，已经 {age} 天，可能有新一期没加进来")
    return notes


# ---------------- IBKR ----------------
def pick_contract(ib):
    from ib_async import Future
    det = ib.reqContractDetails(Future("GC", exchange="COMEX", currency="USD"))
    fut = sorted([d.contract for d in det], key=lambda c: c.lastTradeDateOrContractMonth)
    today = datetime.now(timezone.utc).strftime("%Y%m%d")
    cand = [c for c in fut if c.lastTradeDateOrContractMonth > today][:3]
    vols = []
    for c in cand:
        b = ib.reqHistoricalData(c, endDateTime="", durationStr="2 D", barSizeSetting="1 day", whatToShow="TRADES",
                                 useRTH=False, formatDate=2)
        vols.append(b[-2].volume if len(b) >= 2 else (b[-1].volume if b else 0))
    best = cand[int(np.argmax(vols))]
    return best, {c.localSymbol: float(v) for c, v in zip(cand, vols)}


def fetch_bars(ib, c, duration):
    b = ib.reqHistoricalData(c, endDateTime="", durationStr=duration, barSizeSetting="1 min", whatToShow="TRADES",
                             useRTH=False, formatDate=2)
    if not b:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "instrument_id"])
    df = pd.DataFrame({"open": [float(x.open) for x in b], "high": [float(x.high) for x in b], "low": [float(x.low) for x in b],
                       "close": [float(x.close) for x in b], "volume": [float(x.volume) for x in b]},
                      index=pd.DatetimeIndex([pd.Timestamp(x.date).tz_convert("UTC").tz_localize(None) for x in b]))
    df["instrument_id"] = c.conId
    return df.iloc[:-1]          # 最后一根可能还没走完，不用


def _ts_ms(d):
    t = pd.Timestamp(d)
    t = t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t     # 日线是交易日日期，没有时区
    return int(t.value // 1_000_000)


LONG_SPEC = {"bars_1h": ("1 Y", "2 D", "1 hour"), "bars_1d": ("10 Y", "1 M", "1 day")}   # 第一次拉多长、之后每次补多长


def fetch_long(ib, have=None):
    """小时线 1 年 + 日线 10 年，用连续合约（换月自动接上），给 1 小时以上的周期用。
    have：已有的数据；有的话只补最近一小段再按时间合并，不整段重拉。每一种单独拉，一种失败不影响另一种"""
    from ib_async import ContFuture
    cf = ib.qualifyContracts(ContFuture("GC", exchange="COMEX", currency="USD"))[0]
    out = {}
    for key, (full, recent, size) in LONG_SPEC.items():
        old = (have or {}).get(key) or []
        try:
            b = ib.reqHistoricalData(cf, endDateTime="", durationStr=recent if old else full, barSizeSetting=size,
                                     whatToShow="TRADES", useRTH=False, formatDate=2, timeout=240)
        except Exception as e:
            print(f"{key} 没拉到：{type(e).__name__} {e}", flush=True)
            continue
        if not b:
            print(f"{key} 没拉到（返回为空）", flush=True)
            continue
        new = {_ts_ms(x.date): [_ts_ms(x.date), float(x.open), float(x.high), float(x.low), float(x.close),
                                float(x.volume)] for x in b}
        merged = {r[0]: r for r in old}
        merged.update(new)
        out[key] = [merged[t] for t in sorted(merged)]
    return out


def account_info(ib):
    acct = ib.managedAccounts()
    s = {v.tag: float(v.value) for v in ib.accountSummary() if v.tag in ("NetLiquidation", "TotalCashValue")}
    a = acct[0] if acct else ""
    return {"account": a, "masked": (a[:2] + "•••" + a[-3:]) if a else "", "paper": a.startswith("DU"),
            "net_liq": s.get("NetLiquidation"), "cash": s.get("TotalCashValue")}


# ---------------- 网页 ----------------
class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(APP), **kw)

    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")    # 网页改了以后刷新就能看到，不用旧缓存
        super().end_headers()

    def do_GET(self):
        if self.path.startswith("/api/state"):
            with LOCK:
                st = dict(STATE)
            st["sim"] = SIM.snapshot()
            body = json.dumps(st, default=str).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/":
            self.send_response(302)
            self.send_header("Location", "/live.html")
            self.end_headers()
            return
        return super().do_GET()

    def do_POST(self):
        if not self.path.startswith("/api/sim") or self.client_address[0] != "127.0.0.1":
            self.send_error(404)
            return
        try:
            n = min(int(self.headers.get("Content-Length", 0)), 10_000)
            a = json.loads(self.rfile.read(n) or b"{}")
            with LOCK:
                atr = STATE.get("atr")
            err = SIM.action(a, atr)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        body = json.dumps({"ok": not err, "error": err, "sim": SIM.snapshot()}, default=str).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)


# ---------------- 主循环 ----------------
def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--port", type=int, default=4002, help="IB Gateway 端口：模拟 4002")
    pa.add_argument("--client-id", type=int, default=931)
    pa.add_argument("--delayed", action="store_true", help="用延迟行情（还没订阅实时行情时）")
    pa.add_argument("--model", default=str(HERE / "model"), help="live_results.zip 解压出的 live 文件夹")
    pa.add_argument("--http", type=int, default=8777)
    args = pa.parse_args()
    assert args.port == 4002, "现在只允许连模拟账户（4002）"

    srv = ThreadingHTTPServer(("127.0.0.1", args.http), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"界面：http://127.0.0.1:{args.http}", flush=True)

    model, model_note = None, ""
    try:
        from cbl_numpy import Ensemble
        model = Ensemble(args.model)
        model_note = f"模型已加载：{len(model.models)} 个种子"
    except Exception as e:
        model_note = f"模型没有加载（{type(e).__name__}）：只显示行情和特征"
    print(model_note, flush=True)
    notes = update_macro()
    print("宏观：", "；".join(notes), flush=True)
    params = fl.load_params()
    LOG.mkdir(exist_ok=True)

    from ib_async import IB
    ib = IB()
    ib.connect("127.0.0.1", args.port, clientId=args.client_id, readonly=True, timeout=20)
    if args.delayed:
        ib.reqMarketDataType(3)
    acct = account_info(ib)
    assert acct["paper"], "登录的不是模拟账户（DU 开头），停止"
    c, vols = pick_contract(ib)
    print(f"账户 {acct['masked']}；主力合约 {c.localSymbol}（前一天成交量 {vols}）", flush=True)
    bars = fetch_bars(ib, c, "1 W")
    set_state(status="running", account=acct, contract=c.localSymbol, delayed=args.delayed, macro_notes=notes,
              model_note=model_note, heads=HEADS)
    pred_log = LOG / f"predictions_{datetime.now():%Y%m%d}.csv"
    last_bar = None
    last_long_try = 0.0          # 长周期数据没拉到时，至少隔 5 分钟再试，免得一直卡住
    while True:
        try:
            new = fetch_bars(ib, c, "1800 S")
            bars = pd.concat([bars[~bars.index.isin(new.index)], new]).sort_index()
            bars = bars[bars.index >= bars.index.max() - pd.Timedelta(days=8)]
            t_last = bars.index.max()
            if t_last != last_bar:
                new_bars = bars[bars.index > last_bar] if last_bar is not None else bars.iloc[-1:]
                last_bar = t_last
                X = fl.build(bars, MACRO, params)
                win, why = fl.last_window(X)
                probs = None
                if win is not None and model is not None:
                    p = model.probs(win)[0]                     # (6, 3)：先止盈、先止损、超时
                    probs = [{"side": s, "h": h, "tp": float(p[j, 0]), "sl": float(p[j, 1]), "to": float(p[j, 2])}
                             for j, (s, h) in enumerate(HEADS)]
                    row = {"bar": t_last, **{f"{s}{h}_{k}": float(p[j, i]) for j, (s, h) in enumerate(HEADS)
                                             for i, k in enumerate(["tp", "sl", "to"])}}
                    pd.DataFrame([row]).to_csv(pred_log, mode="a", header=not pred_log.exists(), index=False)
                lag = (pd.Timestamp.now("UTC").tz_localize(None) - t_last).total_seconds() / 60
                tail = bars.iloc[-7 * 24 * 60:]
                set_state(bars=[[int(t.value // 1_000_000), r.open, r.high, r.low, r.close, r.volume]
                                for t, r in tail.iterrows()],
                          probs=probs, last_bar=str(t_last), lag_min=round(lag, 1),
                          window_ok=win is not None, window_note=why,
                          atr=float(X["raw_atr"].iloc[-1]), updated=datetime.now().isoformat(timespec="seconds"),
                          message="")
                atr_now = float(X["raw_atr"].iloc[-1])
                for t, r in new_bars.iterrows():               # 本地模拟账户按每根 K 线检查止盈止损
                    SIM.on_bar(int(t.value // 1_000_000), float(r.open), float(r.high), float(r.low), float(r.close),
                               atr_now, probs if t == t_last else None)
                print(f"{t_last} UTC  收盘 {bars['close'].iloc[-1]}  延迟 {lag:.1f} 分钟  "
                      + (f"做多15先止盈 {probs[0]['tp']:.2f}" if probs else (why or model_note)), flush=True)
            with LOCK:
                need_long = (not STATE.get("bars_1h") or not STATE.get("bars_1d")) and time.time() - last_long_try > 300
            if ib.isConnected() and (need_long or int(time.time()) % 600 < 15):
                last_long_try = time.time()
                set_state(account=account_info(ib))
                try:
                    with LOCK:
                        have = {k: STATE.get(k) for k in LONG_SPEC}
                    set_state(**fetch_long(ib, have))
                    if need_long:
                        with LOCK:
                            print("长周期 K 线：小时线", len(STATE.get("bars_1h") or []), "根，日线",
                                  len(STATE.get("bars_1d") or []), "根", flush=True)
                except Exception as e:
                    print("长周期 K 线更新失败：", type(e).__name__, e, flush=True)
        except Exception as e:
            set_state(message=f"出错：{type(e).__name__}: {e}")
            traceback.print_exc()
            if not ib.isConnected():
                time.sleep(10)
                try:
                    ib.connect("127.0.0.1", args.port, clientId=args.client_id, readonly=True, timeout=20)
                    if args.delayed:
                        ib.reqMarketDataType(3)
                except Exception:
                    pass
        ib.sleep(15)                                          # 每 15 秒看一次有没有新 K 线


if __name__ == "__main__":
    main()
