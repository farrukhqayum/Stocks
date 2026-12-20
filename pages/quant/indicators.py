from __future__ import annotations
import numpy as np
import pandas as pd

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy().sort_index()
    close, high, low, volume = x["Close"], x["High"], x["Low"], x["Volume"]
    prev_close = close.shift(1)
    tr = pd.concat([(high-low), (high-prev_close).abs(), (low-prev_close).abs()], axis=1).max(axis=1)
    x["ATR"] = tr.rolling(14, min_periods=14).mean()
    x["ATR_PCT"] = x["ATR"] / close
    x["SMA20"] = close.rolling(20).mean()
    x["SMA50"] = close.rolling(50).mean()
    x["SMA150"] = close.rolling(150).mean()
    x["HIGH_BREAKOUT"] = high.shift(1).rolling(55).max()
    x["HIGH20"] = high.shift(1).rolling(20).max()
    x["VOL20"] = volume.rolling(20).mean()
    x["DOLLAR_VOL20"] = (close * volume).rolling(20).mean()
    x["RET21"] = close.pct_change(21)
    x["RET63"] = close.pct_change(63)
    x["RET126"] = close.pct_change(126)
    x["RET252"] = close.pct_change(252)
    # Standard 12-1 momentum proxy: 252-session return excluding most recent 21 sessions.
    x["MOM_12_1"] = close.shift(21) / close.shift(252) - 1
    # Pullback recovery proxy.
    x["RSI14"] = _rsi(close, 14)
    x["TREND_QUALITY"] = (close > x["SMA50"]).astype(float) + (x["SMA50"] > x["SMA150"]).astype(float)
    return x

def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def build_feature_panel(data: dict[str, pd.DataFrame], benchmark: pd.DataFrame,
                        min_price: float, min_dollar_volume: float) -> pd.DataFrame:
    rows = []
    spy = add_indicators(benchmark)
    for ticker, raw in data.items():
        x = add_indicators(raw)
        x["Ticker"] = ticker
        x["SPY_RET63"] = spy["Close"].pct_change(63).reindex(x.index)
        x["REL_STRENGTH"] = x["RET63"] - x["SPY_RET63"]
        x["ELIGIBLE"] = (
            (x["Close"] >= min_price) &
            (x["DOLLAR_VOL20"] >= min_dollar_volume) &
            (x["ATR_PCT"].between(0.005, 0.15)) &
            x["MOM_12_1"].notna()
        )
        rows.append(x)
    if not rows:
        return pd.DataFrame()
    panel = pd.concat(rows, keys=[r["Ticker"].iloc[0] for r in rows], names=["Ticker", "Date"])
    panel = panel.reset_index(level=0, drop=True)
    panel.index.name = "Date"
    # Cross-sectional percentile ranks calculated separately on each date.
    # Cross-sectional percentile ranks: compare stocks with one another on each date.
    for col in ["MOM_12_1", "RET126", "RET63", "REL_STRENGTH", "TREND_QUALITY"]:
        panel[col + "_PCT"] = panel.groupby(panel.index)[col].rank(pct=True)
    panel["SCORE"] = (
        0.30 * panel["MOM_12_1_PCT"] +
        0.25 * panel["RET126_PCT"] +
        0.15 * panel["RET63_PCT"] +
        0.20 * panel["REL_STRENGTH_PCT"] +
        0.10 * panel["TREND_QUALITY_PCT"]
    ) * 100
    return panel
