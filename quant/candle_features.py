from __future__ import annotations
import numpy as np
import pandas as pd


def add_candle_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add continuous candlestick-shape features to a daily OHLC DataFrame.

    Every feature is price-independent (ratios, not dollars) so pooled
    models generalize across price levels.
    """
    x = df.copy()
    o, h, l, c = x["Open"], x["High"], x["Low"], x["Close"]

    rng       = (h - l).replace(0, np.nan)              # candle range
    body      = (c - o)                                 # signed body
    body_abs  = body.abs()
    upper     = h - np.maximum(o, c)                    # upper wick
    lower     = np.minimum(o, c) - l                    # lower wick

    # --- 1. Shape ratios (0-1) ---
    x["c_body_ratio"]  = body_abs / rng                 # body as % of range
    x["c_upper_ratio"] = upper    / rng                 # upper wick as % of range
    x["c_lower_ratio"] = lower    / rng                 # lower wick as % of range
    x["c_close_pos"]   = (c - l)  / rng                 # close position in range
    x["c_open_pos"]    = (o - l)  / rng                 # open position in range
    x["c_signed_body"] = body     / rng                 # signed body / range in [-1, 1]

    # --- 2. Normalised by price (comparable across tickers) ---
    x["c_body_pct"]    = body_abs / c                   # body as % of price
    x["c_range_pct"]   = rng      / c                   # range as % of price

    # --- 3. Wick asymmetry ---
    # +1 = only upper wick (bearish rejection), -1 = only lower wick (bullish rejection)
    x["c_wick_skew"] = (upper - lower) / rng

    # --- 4. Multi-bar context ---
    # Position of today's close within last-5 / last-20 bar ranges (0 = at low, 1 = at high)
    h5  = h.rolling(5).max()
    l5  = l.rolling(5).min()
    h20 = h.rolling(20).max()
    l20 = l.rolling(20).min()
    x["c_pos5"]  = (c - l5)  / (h5  - l5 ).replace(0, np.nan)
    x["c_pos20"] = (c - l20) / (h20 - l20).replace(0, np.nan)

    # --- 5. Body trend: sign and size of the last 3 bars' bodies ---
    x["c_body3_sum"] = (body / c).rolling(3).sum()     # 3-bar net body %
    x["c_body3_flip"] = (np.sign(body) != np.sign(body.shift(1))).astype(float)

    # --- 6. Volatility-relative candle ---
    # Compare today's range to the 20-day average range -> "is this a big candle?"
    avg_rng = rng.rolling(20).mean()
    x["c_range_vs_avg"] = rng / avg_rng.replace(0, np.nan)

    # --- 7. Gap features ---
    x["c_gap"]       = (o - c.shift(1)) / c.shift(1)     # overnight gap %
    x["c_gap_fill"]  = (c - o) / (o - c.shift(1)).replace(0, np.nan)
    # ^ If the candle opened with a gap and closed back past it, this is negative
    #   (gap filled). Otherwise it's the fraction of the gap that was extended.

    # --- 8. Volume confirmation (needs Volume column) ---
    if "Volume" in x.columns:
        v = x["Volume"]
        v20 = v.rolling(20).mean()
        x["c_vol_ratio"]   = v / v20.replace(0, np.nan)
        # Body * volume: a big body on big volume is stronger than on low volume
        x["c_body_vol"]    = (body / c) * x["c_vol_ratio"]
        # Directional volume: signed body * vol-ratio (positive = bullish with vol)
        x["c_dir_vol"]     = np.sign(body) * x["c_vol_ratio"]

    return x


CANDLE_FEATURES = [
    "c_body_ratio", "c_upper_ratio", "c_lower_ratio",
    "c_close_pos", "c_open_pos", "c_signed_body",
    "c_body_pct", "c_range_pct", "c_wick_skew",
    "c_pos5", "c_pos20",
    "c_body3_sum", "c_body3_flip",
    "c_range_vs_avg",
    "c_gap", "c_gap_fill",
    "c_vol_ratio", "c_body_vol", "c_dir_vol",
]