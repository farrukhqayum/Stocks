from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------
def _add_ema(df: pd.DataFrame, periods=(20, 50, 200)) -> pd.DataFrame:
    x = df.copy()
    for p in periods:
        x[f"EMA{p}"] = x["Close"].ewm(span=p, adjust=False).mean()
    return x


def _rsi_series(close: pd.Series, period: int = 14, ema_span: int = 20):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    rsi_ema = rsi.ewm(span=ema_span, adjust=False).mean()
    return rsi, rsi_ema


# ---------------------------------------------------------------------------
# Two-color crossover fill (run-split, no bridging artifact)
# ---------------------------------------------------------------------------
def _add_crossover_fill(fig, dates, fast, slow, row,
                        bull_color="rgba(38,166,154,0.20)",
                        bear_color="rgba(239,83,80,0.20)"):
    """Fill between two series, colored by which is on top:

        fast > slow   -> bull_color (green)
        fast < slow   -> bear_color (red)
        fast == slow  -> no fill (transparent)
        NaN in either -> no fill (transparent)
    """
    dates  = pd.DatetimeIndex(dates)
    fast   = np.asarray(fast, dtype=float)
    slow   = np.asarray(slow, dtype=float)
    finite = np.isfinite(fast) & np.isfinite(slow)

    state = np.zeros(len(fast), dtype=int)        # 0 = neutral / NaN
    state[finite & (fast > slow)] =  1            # 1 = bull
    state[finite & (fast < slow)] = -1            # -1 = bear

    runs = []
    i, n = 0, len(state)
    while i < n:
        if state[i] == 0:
            i += 1
            continue
        j = i + 1
        while j < n and state[j] == state[i]:
            j += 1
        runs.append((i, j, int(state[i])))
        i = j

    for start, end, s in runs:
        if end - start < 2:
            continue
        color  = bull_color if s == 1 else bear_color
        xs     = dates[start:end]
        y_slow = slow[start:end]
        y_fast = fast[start:end]

        fig.add_trace(go.Scatter(
            x=xs, y=y_slow, mode="lines",
            line=dict(color="rgba(0,0,0,0)", width=0),
            showlegend=False, hoverinfo="skip",
        ), row=row, col=1)

        fig.add_trace(go.Scatter(
            x=xs, y=y_fast, mode="lines",
            line=dict(color="rgba(0,0,0,0)", width=0),
            fill="tonexty", fillcolor=color,
            showlegend=False, hoverinfo="skip",
        ), row=row, col=1)


# ---------------------------------------------------------------------------
# Timezone helpers
# ---------------------------------------------------------------------------
def _align_tz(ts, target_index):
    """Return `ts` with the same tz as `target_index` (may be None)."""
    target_tz = getattr(target_index, "tz", None)
    ts_tz = getattr(ts, "tz", None)
    if target_tz is None and ts_tz is not None:
        return ts.tz_localize(None)
    if target_tz is not None and ts_tz is None:
        return ts.tz_localize(target_tz)
    if target_tz is not None and ts_tz is not None and str(target_tz) != str(ts_tz):
        return ts.tz_convert(target_tz)
    return ts


# ---------------------------------------------------------------------------
# Main chart builder
# ---------------------------------------------------------------------------
def build_candlestick_chart(df: pd.DataFrame, ticker: str,
                            entry: float | None, tp: float | None, sl: float | None,
                            show_slider: bool = False,
                            default_months: int = 6):
    """Interactive daily candlestick chart.

    - Left-drag pans; box-zoom via modebar; double-click resets to default window.
    - Price and RSI y-axis labels on the right.
    - EMA 20/50/200 at 50% opacity.
    - Fill between EMA20 and EMA50 (green above / red below), transparent at
      equality. Run-split, so no bridging artifact.
    - Fill between RSI 14 and RSI EMA 20 (same rules).
    - Entry / TP / SL as 10-trading-bar forward segments from the last bar.
    - Range slider attaches under the RSI panel when enabled.
    - Hover anywhere → full-height crosshair on both panels.
    - Built-in modebar buttons (draw line / draw rectangle / erase shape).
    - `uirevision` keyed on (ticker, default_months) so changing the default
      window resets the x-range, while pan/zoom otherwise persists.
    """
    x = _add_ema(df)
    rsi, rsi_ema = _rsi_series(x["Close"])

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03,
        row_heights=[0.72, 0.28],
        subplot_titles=(f"{ticker} · Daily OHLC · EMA 20/50/200",
                        "RSI 14 · RSI EMA 20"),
    )

    # ---------- Row 1: EMA20↔EMA50 fill (under candles/EMAs) ----------
    _add_crossover_fill(
        fig, x.index,
        fast=x["EMA20"].to_numpy(),
        slow=x["EMA50"].to_numpy(),
        row=1,
    )

    # ---------- Row 1: candlesticks ----------
    fig.add_trace(go.Candlestick(
        x=x.index, open=x["Open"], high=x["High"], low=x["Low"], close=x["Close"],
        name=ticker, showlegend=False,
        increasing_line_color="#26a69a", increasing_fillcolor="#26a69a",
        decreasing_line_color="#ef5350", decreasing_fillcolor="#ef5350",
    ), row=1, col=1)

    # ---------- Row 1: EMA overlays (50% transparent) ----------
    ema_colors = {
        20:  "rgba(255,167,38,0.5)",
        50:  "rgba(66,165,245,0.5)",
        200: "rgba(171,71,188,0.5)",
    }
    for p in (20, 50, 200):
        fig.add_trace(go.Scatter(
            x=x.index, y=x[f"EMA{p}"], mode="lines",
            line=dict(color=ema_colors[p], width=1.2),
            name=f"EMA {p}",
        ), row=1, col=1)

    # ---------- Row 1: forward Entry / TP / SL (10 trading bars from last bar) ----------
    last_date = x.index[-1]
    end_date  = _align_tz(pd.bdate_range(last_date, periods=11)[-1], x.index)
    pad       = pd.Timedelta(days=7)

    for label, price, color, dash in [
        ("Entry", entry, "#00e676", "solid"),
        ("TP",    tp,    "#29b6f6", "dash"),
        ("SL",    sl,    "#ef5350", "dash"),
    ]:
        if price is None or not np.isfinite(price):
            continue
        # Draw as a 2-point Scatter line instead of add_shape. Scatter traces
        # go through the axis projection directly, so they land at the correct
        # y-value on any axis type (linear, log, etc.).
        fig.add_trace(go.Scatter(
            x=[last_date, end_date],
            y=[float(price), float(price)],
            mode="lines",
            line=dict(color=color, width=1.5, dash=dash),
            showlegend=False,
            hoverinfo="skip",
        ), row=1, col=1)
        # Label at the right end of the segment.
        fig.add_trace(go.Scatter(
            x=[end_date],
            y=[float(price)],
            mode="text",
            text=[f"{label} {float(price):.2f}"],
            textposition="middle right",
            textfont=dict(color=color, size=11),
            showlegend=False,
            hoverinfo="skip",
        ), row=1, col=1)

    # ---------- Row 2: RSI vs RSI_EMA fill (under RSI lines) ----------
    _add_crossover_fill(
        fig, x.index,
        fast=rsi.to_numpy(),
        slow=rsi_ema.to_numpy(),
        row=2,
    )

    # ---------- Row 2: RSI EMA + RSI lines (over fills) ----------
    fig.add_trace(go.Scatter(
        x=x.index, y=rsi_ema, mode="lines",
        line=dict(color="#42a5f5", width=1.3, dash="dot"),
        name="RSI EMA 20",
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=x.index, y=rsi, mode="lines",
        line=dict(color="#ffa726", width=1.3),
        name="RSI 14",
    ), row=2, col=1)

    # ---------- Row 2: reference levels ----------
    for lvl, color in [(70, "#ef5350"), (30, "#26a69a"), (50, "#9e9e9e")]:
        fig.add_hline(y=lvl, row=2, col=1,
                      line=dict(color=color, width=0.7, dash="dot"))

    # ---------- Layout ----------
    fig.update_layout(
        height=640,
        margin=dict(l=10, r=80, t=45, b=10),
        hovermode="x unified",
        dragmode="pan",
        xaxis_rangeslider_visible=False,
        xaxis2_rangeslider_visible=show_slider,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        template="plotly_dark",
        uirevision=f"{ticker}|{default_months}",
    )

    fig.update_yaxes(title_text="Price", side="right", type="log", row=1, col=1)
    fig.update_yaxes(
        title_text="RSI", range=[0, 100], side="right",
        gridcolor="rgba(158,158,158,0.15)",
        row=2, col=1,
    )

    for r in (1, 2):
        fig.update_xaxes(
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            spikecolor="#9e9e9e",
            spikethickness=1,
            spikedash="dot",
            row=r, col=1,
        )

    # Default view: last `default_months` months, plus the forward segment.
    # Both ends aligned to the data index's tz so plotly.js applies them.
    view_start = last_date - pd.DateOffset(months=default_months)
    if view_start < x.index[0]:
        view_start = x.index[0]
    view_start = _align_tz(view_start, x.index)
    view_end   = _align_tz(end_date + pad, x.index)
    x_range    = [view_start, view_end]
    fig.update_xaxes(range=x_range, row=1, col=1)
    fig.update_xaxes(range=x_range, row=2, col=1)

    # ---------- Modebar: built-in buttons only ----------
    # Custom modeBarButtonsToAdd entries require their `click` handler to be a
    # JS function. Streamlit serialises `config` as JSON, so any JS string in
    # `click` arrives as a plain string and plotly.js 2.x aborts trace
    # rendering when it tries to wire it up — leaving only the legend visible.
    # Built-in buttons avoid the problem entirely.
    config = {
        "scrollZoom": True,
        "displaylogo": False,
        "modeBarButtonsToAdd": ["drawline", "drawrect", "eraseshape"],
        "modeBarButtonsToRemove": ["lasso2d"],
        "toImageButtonOptions": {
            "format": "png",
            "filename": f"{ticker}_chart",
            "scale": 2,
        },
    }
    return fig, config