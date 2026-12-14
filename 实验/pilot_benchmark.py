"""
Pilot run for the XAU/USD proposal: times preprocessing, labeling and one-epoch
training of LightGBM, single-layer LSTM and CNN-BiLSTM, then writes a log with
a compute budget.

Usage (Google Colab, GPU runtime):
    !pip install lightgbm
    !python pilot_benchmark.py --csv xauusd_1min.csv
Without --csv, a synthetic random-walk series of the same size is used
(timings are valid; predictive results are meaningless).

CSV columns expected: datetime, open, high, low, close
"""
import argparse, json, platform, time
import numpy as np
import pandas as pd

LOOKBACK = 60
HORIZONS = [15, 30, 60]
K_TP, K_SL = 2.0, 1.0
GAP_MINUTES = 5            # a time jump larger than this starts a new segment
BATCH = 512


# ---------------------------------------------------------------- data
def load_data(path, n_synth=500_874, seed=0):
    if path:
        df = pd.read_csv(path, parse_dates=["datetime"])
        df = df.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)
        df = df[(df.high >= df.low) & (df.close > 0)].reset_index(drop=True)
        return df, "real"
    rng = np.random.default_rng(seed)
    close = 4000 * np.exp(np.cumsum(rng.normal(0, 3e-4, n_synth)))
    openp = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0, 4e-4, n_synth)) * close
    df = pd.DataFrame({
        "datetime": pd.date_range("2025-09-29 05:55", periods=n_synth, freq="min"),
        "open": openp, "close": close,
        "high": np.maximum(openp, close) + spread / 2,
        "low": np.minimum(openp, close) - spread / 2})
    return df, "synthetic"


def build_features(df):
    c, h, l, o = df.close, df.high, df.low, df.open
    f = pd.DataFrame(index=df.index)
    f["ret"] = np.log(c / c.shift(1))
    f["hl_rel"] = (h - c) / c
    f["ll_rel"] = (l - c) / c
    f["oc_rel"] = (o - c) / c
    for w in (5, 15, 60):
        f[f"ma{w}_dist"] = c / c.rolling(w).mean() - 1
        f[f"vol{w}"] = f["ret"].rolling(w).std()
    delta = c.diff()
    up = delta.clip(lower=0).rolling(14).mean()
    dn = (-delta.clip(upper=0)).rolling(14).mean()
    f["rsi14"] = 100 - 100 / (1 + up / (dn + 1e-12))
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    f["atr14_rel"] = atr / c
    ema12, ema26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    f["macd_rel"] = (ema12 - ema26) / c
    return f, atr


def segments(df):
    jump = df.datetime.diff().dt.total_seconds().fillna(60) > GAP_MINUTES * 60
    return jump.cumsum().to_numpy()


def triple_barrier(df, atr, H, direction):
    """Label for a trade entered at open of bar t+1: 0=TP, 1=SL, 2=T (time)."""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    n = len(df)
    entry = df.open.shift(-1).to_numpy()
    a = atr.to_numpy()
    hi, lo = df.high.to_numpy(), df.low.to_numpy()
    sgn = 1 if direction == "long" else -1
    tp = entry + sgn * K_TP * a
    sl = entry - sgn * K_SL * a
    y = np.full(n, -1, dtype=np.int8)
    m = n - H                      # bars t+1 .. t+H must exist
    HW = swv(hi[1:], H)[:m]
    LW = swv(lo[1:], H)[:m]
    if direction == "long":
        hit_tp, hit_sl = HW >= tp[:m, None], LW <= sl[:m, None]
    else:
        hit_tp, hit_sl = LW <= tp[:m, None], HW >= sl[:m, None]
    big = H + 1
    i_tp = np.where(hit_tp.any(1), hit_tp.argmax(1), big)
    i_sl = np.where(hit_sl.any(1), hit_sl.argmax(1), big)
    lab = np.where((i_tp == big) & (i_sl == big), 2,
                   np.where(i_sl <= i_tp, 1, 0))   # same-bar tie -> SL
    y[:m] = lab
    return y


def build_samples(df):
    t0 = time.perf_counter()
    feats, atr = build_features(df)
    t_feat = time.perf_counter() - t0

    t0 = time.perf_counter()
    labels = {}
    for d in ("long", "short"):
        for H in HORIZONS:
            labels[f"{d}_{H}"] = triple_barrier(df, atr, H, d)
    t_label = time.perf_counter() - t0

    seg = segments(df)
    n, Hmax = len(df), max(HORIZONS)
    idx = np.arange(LOOKBACK - 1, n - Hmax)
    ok = (seg[idx - LOOKBACK + 1] == seg[idx + Hmax])
    ok &= ~feats.iloc[idx - LOOKBACK + 1].isna().any(axis=1).to_numpy()
    ok &= np.all([labels[k][idx] >= 0 for k in labels], axis=0)
    idx = idx[ok]
    return feats.to_numpy(np.float32), labels, idx, t_feat, t_label


def split(idx, n):
    a, b = int(n * 0.67), int(n * 0.84)
    gap = max(HORIZONS)
    tr = idx[idx < a - gap]
    va = idx[(idx >= a) & (idx < b - gap)]
    te = idx[idx >= b]
    return tr, va, te


# ---------------------------------------------------------------- models
def lagged_matrix(F, idx, lags=(0, 1, 5, 15, 30, 59)):
    return np.hstack([F[idx - k] for k in lags])


def run_lightgbm(F, y, tr, va):
    import lightgbm as lgb
    Xtr, Xva = lagged_matrix(F, tr), lagged_matrix(F, va)
    t0 = time.perf_counter()
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, verbose=-1)
    m.fit(Xtr, y[tr], eval_set=[(Xva, y[va])])
    fit_s = time.perf_counter() - t0
    return fit_s


def make_torch_models(F_dim, n_heads):
    import torch.nn as nn

    class Heads(nn.Module):
        def __init__(self, d_in):
            super().__init__()
            self.dense = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Dropout(0.2))
            self.heads = nn.ModuleList([nn.Linear(64, 3) for _ in range(n_heads)])

        def forward(self, z):
            z = self.dense(z)
            return [hd(z) for hd in self.heads]

    class CNNBiLSTM(nn.Module):
        def __init__(self, C=32, K=5, U=64):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(F_dim, C, K, padding=K // 2), nn.BatchNorm1d(C), nn.ReLU(),
                nn.Conv1d(C, C, K, padding=K // 2), nn.BatchNorm1d(C), nn.ReLU(), nn.Dropout(0.2))
            self.lstm = nn.LSTM(C, U, batch_first=True, bidirectional=True)
            self.out = Heads(2 * U)

        def forward(self, x):                      # x: B x L x F
            h = self.conv(x.transpose(1, 2)).transpose(1, 2)
            _, (hn, _) = self.lstm(h)              # hn: 2 x B x U
            return self.out(torch_cat(hn))

    class LSTM1(nn.Module):
        def __init__(self, U=64):
            super().__init__()
            self.lstm = nn.LSTM(F_dim, U, batch_first=True)
            self.out = Heads(U)

        def forward(self, x):
            _, (hn, _) = self.lstm(x)
            return self.out(hn[-1])

    return {"CNN-BiLSTM": CNNBiLSTM, "LSTM-1layer": LSTM1}


def torch_cat(hn):
    import torch
    return torch.cat([hn[0], hn[1]], dim=1)


def run_torch(name, cls, F, Y, tr, va, device, epochs=2):
    import torch
    import torch.nn as nn
    Ft = torch.tensor(np.nan_to_num(F), device=device)
    mu, sd = Ft[tr].mean(0), Ft[tr].std(0) + 1e-8      # training-set statistics only
    Ft = (Ft - mu) / sd
    win = Ft.unfold(0, LOOKBACK, 1)                     # (N-L+1) x F x L, view
    Yt = torch.tensor(Y, device=device, dtype=torch.long)
    model = cls().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    n_params = sum(p.numel() for p in model.parameters())
    tr_t = torch.tensor(tr, device=device)
    va_t = torch.tensor(va, device=device)

    def batch(ix):
        return win[ix - LOOKBACK + 1].transpose(1, 2), Yt[ix]

    epoch_s = []
    for ep in range(epochs):
        model.train()
        if device == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        perm = tr_t[torch.randperm(len(tr_t), device=device)]
        for i in range(0, len(perm), BATCH):
            x, y = batch(perm[i:i + BATCH])
            outs = model(x)
            loss = sum(ce(o, y[:, k]) for k, o in enumerate(outs))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval(); vloss = 0.0
        with torch.no_grad():
            for i in range(0, len(va_t), 4096):
                x, y = batch(va_t[i:i + 4096])
                vloss += sum(ce(o, y[:, k]).item() for k, o in enumerate(model(x))) * len(y)
        if device == "cuda": torch.cuda.synchronize()
        epoch_s.append(time.perf_counter() - t0)
        print(f"  {name} epoch {ep+1}: {epoch_s[-1]:.1f}s, val loss {vloss/len(va_t):.4f}")

    # single-sample inference latency (real-time feasibility)
    x, _ = batch(va_t[:1])
    with torch.no_grad():
        for _ in range(10): model(x)
        if device == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200): model(x)
        if device == "cuda": torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) / 200 * 1000
    return {"params": n_params, "epoch_s": epoch_s[-1], "latency_ms": lat_ms}


# ---------------------------------------------------------------- budget
def budget(res, trials=30, epochs=30, buffer=1.5):
    rows = []
    for name, r in res.items():
        if "epoch_s" not in r: continue
        hours = r["epoch_s"] * epochs * trials / 3600
        rows.append((name, r["epoch_s"], hours, hours * buffer))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--prep-only", action="store_true")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()

    df, src = load_data(a.csv)
    F, labels, idx, t_feat, t_label = build_samples(df)
    tr, va, te = split(idx, len(df))
    Y = np.stack([labels[k] for k in labels], axis=1)
    dist = {k: np.bincount(labels[k][tr], minlength=3).tolist() for k in labels}
    log = {"data": src, "bars": len(df), "features": F.shape[1], "samples_total": len(idx),
           "train/val/test": [len(tr), len(va), len(te)],
           "feature_s": round(t_feat, 1), "label_s": round(t_label, 1),
           "train_class_counts[TP,SL,T]": dist, "models": {}}
    print(json.dumps(log, indent=1))
    if a.prep_only:
        return

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log["hardware"] = {"device": device, "python": platform.python_version(),
                       "gpu": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor()}

    yk = list(labels).index("long_30")
    log["models"]["LightGBM (long_30 head only)"] = {"fit_s": round(run_lightgbm(F, Y[:, yk], tr, va), 1)}
    for name, cls in make_torch_models(F.shape[1], Y.shape[1]).items():
        log["models"][name] = run_torch(name, cls, F, Y, tr, va, device)

    rows = budget(log["models"], a.trials, a.epochs)
    lines = ["# Pilot run log", "", f"- Data: {src}, {len(df):,} bars, {F.shape[1]} features",
             f"- Hardware: {log['hardware']}",
             f"- Samples train/val/test: {log['train/val/test']}",
             f"- Feature build: {log['feature_s']} s; labeling (6 heads): {log['label_s']} s", "",
             "| Model | Params | Time/epoch (s) | Inference latency (ms) |", "|---|---|---|---|"]
    for k, r in log["models"].items():
        lines.append(f"| {k} | {r.get('params','-')} | {r.get('epoch_s', r.get('fit_s')):.1f} | "
                     f"{r.get('latency_ms', float('nan')):.2f} |")
    lines += ["", f"## Budget ({a.trials} trials x {a.epochs} epochs, x1.5 buffer)", "",
              "| Model | Time/epoch (s) | Tuning hours | With buffer |", "|---|---|---|---|"]
    for name, e, h, hb in rows:
        lines.append(f"| {name} | {e:.1f} | {h:.1f} | {hb:.1f} |")
    open("pilot_log.md", "w").write("\n".join(lines))
    json.dump(log, open("pilot_log.json", "w"), indent=1, default=float)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
