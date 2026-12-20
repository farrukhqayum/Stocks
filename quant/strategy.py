from __future__ import annotations
import pandas as pd

def market_regime(benchmark: pd.DataFrame, date) -> str:
    x = benchmark.loc[:date]
    if len(x) < 150:
        return "UNKNOWN"
    row = x.iloc[-1]
    # A simple, observable regime filter. Not a crash predictor.
    if pd.notna(row.get("SMA50")) and pd.notna(row.get("SMA150")):
        return "RISK_ON" if row["Close"] > row["SMA150"] and row["SMA50"] > row["SMA150"] else "RISK_OFF"
    return "UNKNOWN"

def entry_signal(row: pd.Series, model: str, min_score: float, volume_multiple: float) -> bool:
    common = (
        bool(row.get("ELIGIBLE", False)) and
        pd.notna(row.get("SCORE")) and row["SCORE"] >= min_score and
        row["Close"] > row["SMA50"] > row["SMA150"] and
        row["REL_STRENGTH"] > 0 and
        pd.notna(row.get("ATR")) and row["ATR"] > 0
    )
    if not common:
        return False
    if model == "breakout":
        return row["Close"] > row["HIGH_BREAKOUT"] and row["Volume"] >= volume_multiple * row["VOL20"]
    if model == "pullback":
        return (
            row["Close"] > row["SMA20"] and
            row["Low"] <= row["SMA20"] * 1.02 and
            row["RSI14"] >= 50 and row["RSI14"] <= 70
        )
    if model == "continuation":
        return row["Close"] > row["HIGH20"] and row["RSI14"] >= 55
    return False

def should_exit(row: pd.Series, min_exit_score: float = 40) -> bool:
    if pd.isna(row.get("SMA50")):
        return False
    score = row.get("SCORE", 100)
    return bool(row["Close"] < row["SMA50"] or (pd.notna(score) and score < min_exit_score))
