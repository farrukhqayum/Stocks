from __future__ import annotations
import numpy as np
import pandas as pd

def performance_metrics(equity: pd.Series, benchmark: pd.Series | None = None):
    equity = equity.dropna()
    if len(equity) < 2:
        return {}
    daily = equity.pct_change().dropna()
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1 if years > 0 and equity.iloc[0] > 0 else np.nan
    dd = equity / equity.cummax() - 1
    vol = daily.std() * np.sqrt(252) if len(daily) else np.nan
    sharpe = (daily.mean() * 252) / (daily.std() * np.sqrt(252)) if daily.std() > 0 else np.nan
    downside = daily[daily < 0].std() * np.sqrt(252)
    sortino = (daily.mean() * 252) / downside if pd.notna(downside) and downside > 0 else np.nan
    calmar = cagr / abs(dd.min()) if dd.min() < 0 else np.nan
    result = {
        "Start": equity.index[0].date(), "End": equity.index[-1].date(),
        "Ending equity": equity.iloc[-1], "CAGR": cagr,
        "Total return": equity.iloc[-1] / equity.iloc[0] - 1,
        "Max drawdown": dd.min(), "Annualized volatility": vol,
        "Sharpe": sharpe, "Sortino": sortino, "Calmar": calmar
    }
    if benchmark is not None:
        b = benchmark.reindex(equity.index).dropna()
        if len(b) > 1:
            byears = (b.index[-1] - b.index[0]).days / 365.25
            result["SPY ending equity"] = b.iloc[-1]
            result["SPY CAGR"] = (b.iloc[-1] / b.iloc[0]) ** (1 / byears) - 1 if byears > 0 else np.nan
            result["SPY max drawdown"] = (b / b.cummax() - 1).min()
    return result

def trade_statistics(trades: pd.DataFrame):
    if trades.empty:
        return {"Trades": 0, "Win rate": np.nan, "Profit factor": np.nan, "Avg trade return": np.nan}
    wins = trades.loc[trades["PnL"] > 0, "PnL"].sum()
    losses = -trades.loc[trades["PnL"] < 0, "PnL"].sum()
    return {
        "Trades": len(trades),
        "Win rate": (trades["PnL"] > 0).mean(),
        "Profit factor": wins / losses if losses > 0 else np.inf,
        "Avg trade return": trades["ReturnPct"].mean() / 100
    }
