# Public demo of the final model (IE7615 microproduct). Run locally: pip install -r requirements.txt && python app.py
import time

import gradio as gr
import pandas as pd

import predictor as pr

try:  # Hugging Face ZeroGPU hardware refuses to start without one @spaces.GPU function; the model itself runs on CPU
    import spaces

    @spaces.GPU
    def _unused_gpu_stub():
        return None
except ImportError:  # running locally
    pass

ABOUT = """
# Gold futures 1-minute barrier predictor (CNN-BiLSTM)

**Who it is for:** a person studying or trading COMEX gold futures (GC) intraday who wants a second opinion on a
trade they are already considering. It is a research demo, **not trading advice**.

**What you give it:** the most recent 1-minute bars of gold futures, either fetched for you from Yahoo Finance
(GC=F, front month) or uploaded as a CSV (`time,open,high,low,close,volume`, times in UTC, at least 300 minutes).

**What it gives back:** for a long or short trade opened at the next minute's open, with a stop-loss
2 x ATR(14) x sqrt(H/15) away and a take-profit at the same distance, the probability that within H = 15, 30 or 60
minutes the **take-profit is hit first**, the **stop-loss is hit first**, or **neither** (timeout).
Predictions a person should check are flagged.
"""

LIMITS = """
### Limits — read before using
* **Weak signal.** On 145 unseen trading days (test set, Mar–Sep 2026) the model's ranking of "take-profit first"
  vs "stop-loss first" had AUC 0.513 (95% CI 0.511–0.516; 0.5 = coin flip). It beats always predicting the
  historical class shares (log-loss improvement 0.024 ± 0.004 over 3 seeds), but on **no** test minute was
  "take-profit first" more likely than "stop-loss first": entering at the ask and exiting at the bid costs a spread.
* **Trained on one market and period:** COMEX gold futures, training data Dec 2022 – Aug 2025. Other instruments,
  other bar sizes, or very different market regimes are outside what it has seen; performance fell from validation
  (0.027) to test (0.024).
* **Data here is not the training data.** The model was trained on CME trade data; Yahoo's GC=F bars are free,
  may be delayed, and can differ slightly. A contract roll appears as a price jump.
* **No costs beyond the spread** (fees, slippage) and no position sizing. The probabilities are not calibrated for
  other stop or target distances.
* **Not for automated trading.** Use it as one input for a person's decision.
"""

TEMPLATE = "time,open,high,low,close,volume\n2026-12-18 14:00:00,3680.1,3681.0,3679.8,3680.6,412\n" \
           "2026-12-18 14:01:00,3680.6,3680.9,3679.5,3679.7,388\n"


def _render(r, src, sec_fetch):
    tbl = pd.DataFrame([{
        "Trade": f"{x['side']} {x['h']} min",
        "TP first": f"{x['tp']:.1%}",
        "SL first": f"{x['sl']:.1%}",
        "Neither": f"{x['to']:.1%}",
        "Usual TP / SL": f"{x['base_tp']:.0%} / {x['base_sl']:.0%}",
        "TP / SL price": f"{x['tp_px']:.1f} / {x['sl_px']:.1f}",
        "Seed spread": f"{x['sd']:.3f}" + (" ⚠" if x["sd"] > pr.SEED_SD_FLAG else ""),
    } for x in r["rows"]])
    if r["flags"]:
        head = "## ⚠ CHECK BEFORE USING THIS PREDICTION\n" + "\n".join(f"* {f}" for f in r["flags"])
    else:
        head = ("## ✓ No warning flags\nThe 3 model copies agree and the inputs look like the training data. "
                "The signal is still weak — see Limits.")
    head += (f"\n\n**Last complete bar:** {r['t_last']:%Y-%m-%d %H:%M} UTC · close {r['close']:.1f} · "
             f"ATR(14) {r['atr']:.2f} · source: {src} · {r['n_bars']:,} bars used")
    timing = (f"Response time: data {sec_fetch:.2f} s · features {r['sec_features']:.3f} s · "
              f"model (3 seeds) {r['sec_model']:.3f} s · total {sec_fetch + r['sec_total']:.2f} s")
    chart = pd.DataFrame({"time (your local time)": r["closes"].index, "close": r["closes"].to_numpy()})
    return head, tbl, chart, timing


def _error(msg):
    return f"## ✗ Cannot make a prediction\n{msg}", None, None, ""


def run_yahoo():
    try:
        notes = pr.update_macro()
        t = time.perf_counter()
        bars = pr.fetch_yahoo()
        sec = time.perf_counter() - t
        head, tbl, chart, timing = _render(pr.predict(bars), "Yahoo Finance GC=F", sec)
        if notes:
            head += "\n\n" + " · ".join(notes)
        return head, tbl, chart, timing
    except pr.InputError as e:
        return _error(str(e))


def run_csv(file):
    if file is None:
        return _error("Choose a CSV file first.")
    try:
        pr.update_macro()
        t = time.perf_counter()
        bars = pr.read_csv(file)
        sec = time.perf_counter() - t
        return _render(pr.predict(bars), "uploaded CSV", sec)
    except pr.InputError as e:
        return _error(str(e))
    except Exception as e:  # anything unexpected: a clear message instead of a stack trace
        return _error(f"Unexpected problem with this file ({type(e).__name__}). "
                      "Check it follows the template: time,open,high,low,close,volume.")


def template_file():
    p = "csv_template.csv"
    with open(p, "w") as fh:
        fh.write(TEMPLATE)
    return p


with gr.Blocks(title="Gold 1-minute barrier predictor") as demo:
    gr.Markdown(ABOUT)
    with gr.Row():
        with gr.Column():
            b1 = gr.Button("Predict from the latest Yahoo Finance data", variant="primary")
        with gr.Column():
            f = gr.File(label="Or upload 1-minute bars (CSV)", file_types=[".csv"], type="filepath")
            with gr.Row():
                b2 = gr.Button("Predict from my CSV")
                b3 = gr.DownloadButton("CSV template", value=template_file)
    status = gr.Markdown()
    table = gr.Dataframe(label="Probabilities for a trade opened at the next minute's open (TP = take-profit, SL = stop-loss; Usual = share in the training data; seed spread = disagreement of the 3 model copies)", wrap=False)
    plot = gr.LinePlot(x="time (your local time)", y="close", label="Last 240 minutes (close)", height=260)
    timing = gr.Markdown()
    gr.Markdown(LIMITS)
    gr.Markdown(open("CODE_VERSION.txt").read().replace("\n", "  \n").join(
        ["<details><summary>Prediction code version (same files as the evaluation)</summary>\n\n", "\n</details>"]))
    b1.click(run_yahoo, outputs=[status, table, plot, timing])
    b2.click(run_csv, inputs=f, outputs=[status, table, plot, timing])
    demo.load(pr.update_macro)                      # refresh macro data in the background when a page opens

if __name__ == "__main__":
    demo.launch()
