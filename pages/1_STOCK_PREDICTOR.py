import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
from datetime import datetime
from quant.data import clean_tickers, download_prices
from quant.model import features, train_predict, DIRECTION_CUTOFF
from quant.charts import build_candlestick_chart

st.set_page_config(
    page_title="ML Multiple Stocks Combined Scan",
    page_icon="📈",
    layout="wide",
)

# ---------- Session state ----------
if "model_history" not in st.session_state:
    st.session_state["model_history"] = []

# ---------- Hero ----------
st.markdown("""
<style>
.hero { padding: 1.2rem 0 0.8rem 0; }
.hero h1 {
  font-size: 2.4rem; font-weight: 700; margin: 0 0 0.25rem 0;
  background: linear-gradient(90deg, #26a69a 0%, #42a5f5 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { color: #9e9e9e; font-size: 1.05rem; margin: 0; }
</style>
<div class="hero">
  <h1>📈 ML Multiple Stocks</h1>
  <p>Machine-learning trade planner for US equities · yfinance data ·
  long-only · chronological holdout validation</p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ---------- Home: ticker bar + run ----------
col_tickers, col_run = st.columns([4, 1])
with col_tickers:
    tickers_txt = st.text_input(
        "Ticker universe",
        value="AAPL, MSFT, NVDA, AMZN, META, GOOGL, AVGO, JPM, COIN, MSTR, QCOM, SWKS, IBM, CRM, SNOW, BABA, XPEV, INTC, SNDK",
        placeholder="Comma- or space-separated tickers",
        help="US tickers separated by commas or spaces. SPY is the benchmark automatically.",
    )
with col_run:
    st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
    run = st.button("🚀 Run analysis", type="primary", use_container_width=True)

tickers = [t for t in clean_tickers(tickers_txt) if t != "SPY"]

# ---------- Advanced settings (hidden behind toggle) ----------
with st.expander("⚙️ Advanced settings", expanded=False):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        period = st.selectbox("History", ["2y", "3y", "5y", "10y"], index=2)
        horizon = st.slider("Prediction horizon (days)", 5, 30, 10)
    with c2:
        tp_mult = st.slider("Take profit (ATR)", 1.0, 6.0, 1.3, 0.25)
        sl_mult = st.slider("Stop loss (ATR)", 0.5, 4.0, 0.75, 0.25)
    with c3:
        pmin = st.slider("Min TP-first probability", 0.40, 0.90, 0.52, 0.01)
        upmin = st.slider("Min upward probability", 0.40, 0.90, 0.52, 0.01)
    with c4:
        commission_bps = st.number_input("Commission (bps/side)", 0.0, 50.0, 1.0, 0.5)
        slippage_bps = st.number_input("Slippage (bps/side)", 0.0, 50.0, 5.0, 0.5)

# ---------- Training ----------
if run:
    if not tickers:
        st.error("Enter at least one ticker.")
        st.stop()

    with st.spinner("📥 Downloading daily adjusted OHLCV from Yahoo Finance..."):
        try:
            prices = download_prices(tickers, period)
        except Exception as e:
            st.error(str(e)); st.stop()

    missing = sorted(set(tickers) - set(prices))
    if missing:
        st.warning("No Yahoo Finance data for: " + ", ".join(missing))

    valid = {k: v for k, v in prices.items() if k != "SPY" and len(v) >= 260}
    if "SPY" not in prices:
        st.error("SPY benchmark unavailable."); st.stop()
    if not valid:
        st.error("No valid tickers with at least 260 daily bars."); st.stop()

    with st.spinner("🧠 Engineering features and fitting pooled ML models..."):
        try:
            panel = features(valid, prices["SPY"])
            pred_new, met_new = train_predict(panel, horizon, tp_mult, sl_mult)
        except Exception as e:
            st.error(f"Training failed: {e}"); st.stop()

    st.session_state["pred"] = pred_new
    st.session_state["met"]  = met_new
    st.session_state["valid"] = valid
    st.session_state["training_params"] = {
        "tickers": tuple(tickers), "period": period,
        "horizon": horizon, "tp_mult": tp_mult, "sl_mult": sl_mult,
    }

    st.session_state["model_history"].append({
        "timestamp":     datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "tickers_in":    len(tickers),
        "tickers_used":  len(valid),
        "period":        period,
        "horizon":       horizon,
        "tp_atr":        tp_mult,
        "sl_atr":        sl_mult,
        "direction_acc": round(met_new["direction_accuracy"] * 100, 1),
        "tp_auc":        round(met_new["tp_auc"], 3) if pd.notna(met_new["tp_auc"]) else None,
        "split":         met_new["split"],
    })
    if len(st.session_state["model_history"]) > 50:
        st.session_state["model_history"] = st.session_state["model_history"][-50:]

# ---------- Home: model history ----------
col_h, col_clr = st.columns([5, 1])
with col_h:
    st.markdown("#### 🕘 Model history")
with col_clr:
    if st.session_state["model_history"]:
        if st.button("Clear", use_container_width=True, key="clear_hist"):
            st.session_state["model_history"] = []
            st.rerun()

if st.session_state["model_history"]:
    hist = pd.DataFrame(st.session_state["model_history"])
    st.dataframe(
        hist, use_container_width=True, hide_index=True,
        column_config={
            "timestamp":     st.column_config.TextColumn("Timestamp"),
            "tickers_in":    st.column_config.NumberColumn("Tickers (in)",   format="%d"),
            "tickers_used":  st.column_config.NumberColumn("Tickers (used)", format="%d"),
            "period":        st.column_config.TextColumn("Period"),
            "horizon":       st.column_config.NumberColumn("Horizon",        format="%d"),
            "tp_atr":        st.column_config.NumberColumn("TP ATR",         format="%.2f"),
            "sl_atr":        st.column_config.NumberColumn("SL ATR",         format="%.2f"),
            "direction_acc": st.column_config.NumberColumn("Dir Acc %",      format="%.1f"),
            "tp_auc":        st.column_config.NumberColumn("TP AUC",         format="%.2f"),
            "split":         st.column_config.TextColumn("Holdout start"),
        },
    )
else:
    st.caption("No runs yet. Enter tickers above and click **Run analysis**.")

# ---------- Results ----------
if "pred" not in st.session_state:
    st.info(
        "👆 Enter your ticker universe above and click **Run analysis** "
        "to generate predictions and interactive charts."
    )
    st.stop()

pred   = st.session_state["pred"]
met    = st.session_state["met"]
valid  = st.session_state["valid"]
stored = st.session_state["training_params"]

current_params = {
    "tickers": tuple(tickers), "period": period,
    "horizon": horizon, "tp_mult": tp_mult, "sl_mult": sl_mult,
}
if stored != current_params:
    st.warning(
        "⚠️ Training parameters changed since the last run. "
        "Results below reflect the **stored** training set. "
        "Click **Run analysis** to refresh."
    )

# Recompute display-only fields with current thresholds / costs
pred = pred.copy()
pred["Direction"] = pred.P_Up.map(lambda x: "UP" if x >= DIRECTION_CUTOFF else "DOWN")

def classify(row, pmin, upmin, cutoff):
    up_ok   = row.P_Up       >= cutoff
    tp_ok   = row.P_TP_First >= pmin
    prob_ok = row.P_Up       >= upmin
    if up_ok and tp_ok and prob_ok:
        return "BUY"
    if (not up_ok) or (row.P_TP_First < pmin * 0.75):
        return "AVOID"
    return "WATCH"

pred["Signal"] = pred.apply(lambda r: classify(r, pmin, upmin, DIRECTION_CUTOFF), axis=1)

out = pred.reset_index().rename(columns={"index": "Date"})
out["P_Up"]            = (out.P_Up * 100).round(1)
out["P_TP_First"]      = (out.P_TP_First * 100).round(1)
out["Expected_Return"] = (out.Expected_Return * 100).round(2)
cost_pct = 2.0 * (commission_bps + slippage_bps) / 100.0
out["Expected_Return_Net"] = (out.Expected_Return - cost_pct).round(2)

for c in ["Close", "ATR", "Entry_Reference", "TP", "SL"]:
    out[c] = out[c].round(2)

order = {"BUY": 0, "WATCH": 1, "AVOID": 2}
out["_o"] = out["Signal"].map(order)
out = out.sort_values(["_o", "P_TP_First"], ascending=[True, False]).drop(columns="_o")

st.divider()
st.markdown("### 📊 Latest results")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("BUY",   int((out["Signal"] == "BUY").sum()))
m2.metric("WATCH", int((out["Signal"] == "WATCH").sum()))
m3.metric("AVOID", int((out["Signal"] == "AVOID").sum()))
m4.metric("Direction accuracy", f"{met['direction_accuracy']*100:.1f}%")
m5.metric("TP-first AUC",
          f"{met['tp_auc']:.2f}" if pd.notna(met["tp_auc"]) else "n/a")

tab_pred, tab_charts, tab_diag = st.tabs(
    ["Predictions", "Interactive charts", "Diagnostics"]
)

with tab_pred:
    st.caption(
        f"Directional cutoff: P(Up) ≥ {DIRECTION_CUTOFF:.2f} → UP, else DOWN. "
        f"Expected return net of {cost_pct:.2f}% round-trip cost "
        f"(commission {commission_bps:.1f} + slippage {slippage_bps:.1f} bps/side). "
        f"Row colors: green = BUY · yellow = WATCH · gray = AVOID."
    )
    cols = ["Ticker", "Signal", "Direction", "Close", "P_Up", "P_TP_First",
            "Expected_Return", "Expected_Return_Net",
            "ATR", "Entry_Reference", "TP", "SL"]
    table = out[cols]

    def _row_style(row):
        sig = row["Signal"]
        n = len(row)
        if sig == "BUY":
            return ["background-color: rgba(38,166,154,0.18); color: #26a69a; font-weight: 600"] * n
        if sig == "WATCH":
            return ["color: #ffa726"] * n
        if sig == "AVOID":
            return ["color: #6b6b6b; background-color: rgba(128,128,128,0.10)"] * n
        return [""] * n

    st.dataframe(
        table.style.apply(_row_style, axis=1),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Ticker":              st.column_config.TextColumn("Ticker"),
            "Signal":              st.column_config.TextColumn("Signal"),
            "Direction":           st.column_config.TextColumn("Direction"),
            "Close":               st.column_config.NumberColumn("Close",             format="%.2f"),
            "P_Up":                st.column_config.NumberColumn("P_Up (%)",          format="%.1f"),
            "P_TP_First":          st.column_config.NumberColumn("P_TP_First (%)",    format="%.1f"),
            "Expected_Return":     st.column_config.NumberColumn("Exp Ret (%)",       format="%.2f"),
            "Expected_Return_Net": st.column_config.NumberColumn("Exp Ret Net (%)",   format="%.2f"),
            "ATR":                 st.column_config.NumberColumn("ATR",               format="%.2f"),
            "Entry_Reference":     st.column_config.NumberColumn("Entry Ref",         format="%.2f"),
            "TP":                  st.column_config.NumberColumn("TP",                format="%.2f"),
            "SL":                  st.column_config.NumberColumn("SL",                format="%.2f"),
        },
    )
    st.download_button(
        "⬇️ Download CSV",
        out[cols].to_csv(index=False),
        "ticker_predictions.csv", "text/csv",
    )

with tab_charts:
    st.caption(
        "Mouse wheel = zoom · left-drag = pan · double-click = reset · "
        "hover anywhere to sync the crosshair across price & RSI."
    )

    col_opt, col_win = st.columns([1, 2])
    with col_opt:
        use_slider = st.checkbox("Range slider", value=False, key="chart_slider")
    with col_win:
        default_months = st.selectbox(
            "Default window", [3, 6, 12, 24, 60], index=1, key="chart_window",
            format_func=lambda m: f"{m} months",
        )

    def render_chart(tkr: str):
        row = out[out["Ticker"] == tkr].iloc[0]
        df = valid.get(tkr)
        if df is None or len(df) < 30:
            st.info(f"{tkr}: not enough data to draw a chart.")
            return
        fig, cfg = build_candlestick_chart(
            df, tkr, row["Entry_Reference"], row["TP"], row["SL"],
            show_slider=use_slider,
            default_months=default_months,
        )
        st.markdown(
            f"**{tkr}** · **{row['Signal']}** · {row['Direction']} · "
            f"P(Up)={row['P_Up']:.1f}% · P(TP-first)={row['P_TP_First']:.1f}% · "
            f"ExpRet={row['Expected_Return']:.2f}% "
            f"(net {row['Expected_Return_Net']:.2f}%)"
        )
        st.plotly_chart(fig, use_container_width=True, config=cfg)

    all_tickers = out["Ticker"].tolist()
    if not all_tickers:
        st.info("No tickers to chart.")
    elif len(all_tickers) == 1:
        render_chart(all_tickers[0])
    else:
        chart_tabs = st.tabs([f"{t}" for t in all_tickers])
        for chart_tab, tkr in zip(chart_tabs, all_tickers):
            with chart_tab:
                render_chart(tkr)

with tab_diag:
    a, b, c, d = st.columns(4)
    a.metric("Direction accuracy", f"{met['direction_accuracy']*100:.1f}%")
    b.metric("Direction AUC",
             f"{met['direction_auc']:.3f}" if pd.notna(met["direction_auc"]) else "n/a")
    c.metric("TP-first AUC",
             f"{met['tp_auc']:.3f}" if pd.notna(met["tp_auc"]) else "n/a")
    d.metric("TP-first Brier", f"{met['tp_brier']:.3f}")
    st.write(
        f"Holdout starts **{met['split']}** · "
        f"Train rows **{met['train_rows']:,}** · "
        f"Test rows **{met['test_rows']:,}**"
    )
    st.warning(
        "Holdout metrics are diagnostics, not strategy returns or proof of "
        "profitability. Portfolio-level walk-forward backtesting is not included."
    )
