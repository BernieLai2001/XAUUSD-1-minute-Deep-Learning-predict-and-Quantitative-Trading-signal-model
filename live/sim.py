# 本地模拟交易：只在这台电脑上记账，不向盈透发送任何订单
# 规则和训练标签（gold_dl/labels.py）一致：
#   信号出在第 t 分钟收盘，第 t+1 分钟开盘入场；做多按卖价（≈ 成交价 + 半个价差）买入，之后看买价（≈ 成交价 − 半个价差）碰线，做空反过来
#   止损距离 = 2 × ATR × √(H / 15)，止盈距离 = 止损距离 × rr（rr = 1）；从入场那一分钟起，H 分钟内先碰到哪条线就按哪条线平仓
#   同一分钟两条线都碰到按止损算；H 分钟都没碰到，按第 H 分钟收盘平仓（超时）
#   盈透的成交价 K 线没有买卖价，价差按训练集中位数 1 跳（0.1 美元）估计
import json
import math
import threading
from datetime import datetime
from pathlib import Path

POINT = 100.0           # GC 每点 100 美元
COST = 2.52 * 2         # 每手来回手续费（和标签用的同一个数）
K_SL, RR, BASE_H = 2.0, 1.0, 15
HOLDS = (15, 30, 60)
HALF = 0.05             # 半个价差（美元）


def sl_dist(atr, hold):
    return K_SL * atr * math.sqrt(hold / BASE_H)


class Sim:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.s = self._fresh(100_000.0)
        if self.path.exists():
            try:
                self.s.update(json.loads(self.path.read_text()))
            except Exception:
                pass

    @staticmethod
    def _fresh(cap):
        return {"capital": cap, "realized": 0.0, "positions": [], "history": [], "equity": [],
                "auto": True, "thresh": 0.44, "qty": 1, "next_id": 1, "last_px": None, "last_t": None,
                "created": datetime.now().isoformat(timespec="seconds")}

    def _save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.s))
        tmp.replace(self.path)

    # ---------- 下单（本地）：先挂着，下一分钟开盘成交 ----------
    def _open(self, side, hold, atr, t, why):
        p = {"id": self.s["next_id"], "side": side, "hold": int(hold), "qty": self.s["qty"], "why": why,
             "signal_t": t, "atr": atr, "pending": True, "entry": None, "tp": None, "sl": None, "t": None,
             "left": int(hold)}
        self.s["next_id"] += 1
        self.s["positions"].append(p)
        return p

    @staticmethod
    def _exit_px(p, px):
        """平仓价：做多按买价卖出，做空按卖价买回"""
        return px - HALF if p["side"] == "long" else px + HALF

    def _close(self, p, px, t, result):
        if p.get("pending"):
            return
        pnl = ((px - p["entry"]) if p["side"] == "long" else (p["entry"] - px)) * POINT * p["qty"] - COST * p["qty"]
        self.s["realized"] += pnl
        self.s["history"].append({**p, "exit": round(px, 2), "exit_t": t, "result": result, "pnl": round(pnl, 2)})
        self.s["history"] = self.s["history"][-500:]

    def unrealized(self):
        px = self.s["last_px"]
        if px is None:
            return 0.0
        return sum(((self._exit_px(p, px) - p["entry"]) if p["side"] == "long" else (p["entry"] - self._exit_px(p, px)))
                   * POINT * p["qty"] for p in self.s["positions"] if not p.get("pending"))

    # ---------- 每根新 K 线调用一次 ----------
    def on_bar(self, t, o, h, l, c, atr, probs):
        with self.lock:
            keep = []
            for p in self.s["positions"]:
                if p.get("pending"):                  # 上一分钟的信号：这一分钟开盘成交
                    d = sl_dist(p["atr"], p["hold"])
                    e = o + HALF if p["side"] == "long" else o - HALF
                    p.update(pending=False, entry=round(e, 2), t=t,
                             tp=round(e + RR * d if p["side"] == "long" else e - RR * d, 2),
                             sl=round(e - d if p["side"] == "long" else e + d, 2))
                if p["side"] == "long":               # 做多看买价 ≈ 成交价 − 半个价差
                    hit_tp, hit_sl = h - HALF >= p["tp"], l - HALF <= p["sl"]
                else:                                 # 做空看卖价 ≈ 成交价 + 半个价差
                    hit_tp, hit_sl = l + HALF <= p["tp"], h + HALF >= p["sl"]
                p["left"] -= 1
                if hit_sl:
                    self._close(p, p["sl"], t, "sl")
                elif hit_tp:
                    self._close(p, p["tp"], t, "tp")
                elif p["left"] <= 0:
                    self._close(p, self._exit_px(p, c), t, "timeout")
                else:
                    keep.append(p)
            self.s["positions"] = keep
            self.s["last_px"], self.s["last_t"] = c, t
            decision = None
            if probs:
                best = max(probs, key=lambda x: x["tp"])
                decision = {"side": best["side"], "h": best["h"], "tp": best["tp"], "thresh": self.s["thresh"],
                            "auto": self.s["auto"], "entered": False}
                if self.s["auto"] and best["tp"] >= self.s["thresh"] and atr and atr > 0 \
                        and not any(p["why"] == "model" for p in self.s["positions"]):
                    self._open(best["side"], best["h"], atr, t, "model")
                    decision["entered"] = True
            self.s["decision"] = decision
            eq = self.s["capital"] + self.s["realized"] + self.unrealized()
            self.s["equity"].append([t, round(eq, 2)])
            self.s["equity"] = self.s["equity"][-3000:]
            self._save()

    # ---------- 网页上的操作 ----------
    def action(self, a, atr):
        with self.lock:
            kind = a.get("action")
            px, t = self.s["last_px"], self.s["last_t"]
            if kind == "open":
                if px is None or not atr:
                    return "还没有行情，不能下单"
                side, hold = a.get("side"), int(a.get("hold", 15))
                if side not in ("long", "short") or hold not in HOLDS:
                    return "参数不对"
                self._open(side, hold, atr, t, "manual")
            elif kind == "close":
                for p in [p for p in self.s["positions"] if p["id"] == a.get("id")]:
                    self._close(p, self._exit_px(p, px), t, "manual")
                self.s["positions"] = [p for p in self.s["positions"] if p["id"] != a.get("id")]
            elif kind == "close_all":
                for p in self.s["positions"]:
                    self._close(p, self._exit_px(p, px), t, "manual")
                self.s["positions"] = []
            elif kind == "settings":
                if "auto" in a:
                    self.s["auto"] = bool(a["auto"])
                if "thresh" in a:
                    self.s["thresh"] = min(0.95, max(0.05, float(a["thresh"])))
                if "qty" in a:
                    self.s["qty"] = int(min(10, max(1, int(a["qty"]))))
            elif kind == "reset":
                cap = float(a.get("capital", 100_000))
                keep = {k: self.s.get(k) for k in ("auto", "thresh", "qty", "last_px", "last_t", "decision")}
                self.s = {**self._fresh(max(1000.0, cap)), **keep}
            else:
                return "未知操作"
            self._save()
            return ""

    def snapshot(self):
        with self.lock:
            s = dict(self.s)
            s["unrealized"] = round(self.unrealized(), 2)
            s["equity_now"] = round(s["capital"] + s["realized"] + s["unrealized"], 2)
            s["point"], s["cost"], s["k_sl"], s["rr"], s["half_spread"] = POINT, COST, K_SL, RR, HALF
            return s
