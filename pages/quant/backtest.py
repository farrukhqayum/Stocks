from __future__ import annotations
import math
import numpy as np
import pandas as pd
from .indicators import add_indicators
from .strategy import market_regime, entry_signal, should_exit

def run_backtest(data: dict[str, pd.DataFrame], benchmark: pd.DataFrame,
                 start_cash: float = 10000, max_positions: int = 8,
                 max_position_weight: float = 0.20, commission_bps: float = 1,
                 slippage_bps: float = 5, initial_stop_atr: float = 2.5,
                 trailing_stop_atr: float = 3.0, entry_model: str = "breakout",
                 min_score: float = 80, volume_multiple: float = 1.2,
                 drawdown_halt: float = 0.12, min_price: float = 10,
                 min_dollar_volume: float = 20_000_000):
    """
    Signals are evaluated at close t and executed at open t+1.
    Stop levels are known from the prior close; gap-through stops fill at next open.
    Portfolio drawdown halt is scheduled for the next open after the threshold is
    breached at a close. Real gaps can exceed the target drawdown.
    """
    if not data:
        raise ValueError("No stock price data was loaded.")
    benchmark = add_indicators(benchmark)
    panel_rows = []
    for ticker, raw in data.items():
        x = add_indicators(raw)
        x["Ticker"] = ticker
        panel_rows.append(x)
    dates = sorted(set().union(*[set(x.index) for x in panel_rows], set(benchmark.index)))
    dates = pd.DatetimeIndex(dates).sort_values()
    # Build date-indexed feature panel with cross-sectional ranks.
    from .indicators import build_feature_panel
    panel = build_feature_panel(data, benchmark, min_price, min_dollar_volume)
    by_date = {d: g for d, g in panel.groupby(level=0)}
    bars = {t: add_indicators(df) for t, df in data.items()}

    cash = float(start_cash)
    positions = {}  # ticker -> shares, entry, high_close, stop, entry_date
    pending_halt = False
    halted = False
    peak_equity = float(start_cash)
    equity_rows, trade_rows = [], []
    cost_rate = (commission_bps + slippage_bps) / 10000.0
    benchmark_close = benchmark["Close"].reindex(dates).ffill()
    spy_start = benchmark_close.dropna().iloc[0] if benchmark_close.notna().any() else np.nan
    spy_shares = start_cash / spy_start if pd.notna(spy_start) and spy_start > 0 else 0

    for i, date in enumerate(dates):
        # Previous completed session's signals are used for today's open.
        prev_date = dates[i-1] if i > 0 else None
        prev_features = by_date.get(prev_date, pd.DataFrame()) if prev_date is not None else pd.DataFrame()
        # Mark current available open/low/close data.
        todays = {}
        for ticker, frame in bars.items():
            if date in frame.index:
                todays[ticker] = frame.loc[date]

        # Forced liquidation after prior close drawdown trigger.
        if pending_halt and not halted:
            for ticker in list(positions):
                bar = todays.get(ticker)
                if bar is not None and pd.notna(bar["Open"]):
                    pos = positions.pop(ticker)
                    fill = float(bar["Open"]) * (1 - cost_rate)
                    proceeds = pos["shares"] * fill
                    cash += proceeds
                    trade_rows.append(_trade_record(ticker, pos, date, fill, "DRAWDOWN_HALT"))
            halted = True
            pending_halt = False

        # Execute regime and trend exits using information known at the prior close.
        if not halted and prev_date is not None:
            prev_regime = market_regime(benchmark, prev_date)
            prev_lookup = prev_features.set_index("Ticker") if prev_features is not None and not prev_features.empty else pd.DataFrame()
            for ticker in list(positions):
                regime_exit = prev_regime == "RISK_OFF"
                trend_exit = ticker in prev_lookup.index and should_exit(prev_lookup.loc[ticker])
                if regime_exit or trend_exit:
                    bar = todays.get(ticker)
                    if bar is not None and pd.notna(bar["Open"]):
                        pos = positions.pop(ticker)
                        fill = float(bar["Open"]) * (1 - cost_rate)
                        cash += pos["shares"] * fill
                        reason = "MARKET_REGIME_EXIT" if regime_exit else "TREND_EXIT"
                        trade_rows.append(_trade_record(ticker, pos, date, fill, reason))

        # Intraday stop checks using stop known at prior close.
        if not halted:
            for ticker in list(positions):
                bar = todays.get(ticker)
                if bar is None:
                    continue
                pos = positions[ticker]
                stop = pos["stop"]
                if pd.notna(bar["Open"]) and bar["Open"] <= stop:
                    raw_fill = float(bar["Open"])
                elif pd.notna(bar["Low"]) and bar["Low"] <= stop:
                    raw_fill = float(stop)
                else:
                    raw_fill = None
                if raw_fill is not None:
                    pos = positions.pop(ticker)
                    fill = raw_fill * (1 - cost_rate)
                    cash += pos["shares"] * fill
                    trade_rows.append(_trade_record(ticker, pos, date, fill, "ATR_STOP"))

        # Enter new positions at today's open based on yesterday's close signals.
        if not halted and prev_date is not None and not prev_features.empty:
            regime = market_regime(benchmark, prev_date)
            if regime == "RISK_ON":
                candidates = []
                for _, row in prev_features.iterrows():
                    ticker = row["Ticker"]
                    if ticker in positions or ticker not in todays:
                        continue
                    if entry_signal(row, entry_model, min_score, volume_multiple):
                        candidates.append(row)
                candidates.sort(key=lambda r: float(r["SCORE"]), reverse=True)
                slots = max(0, max_positions - len(positions))
                for row in candidates[:slots]:
                    ticker = row["Ticker"]
                    bar = todays[ticker]
                    if pd.isna(bar["Open"]) or pd.isna(row["ATR_PCT"]):
                        continue
                    open_price = float(bar["Open"])
                    # Inverse-volatility weights across current holdings + new candidate.
                    current_equity = cash + sum(
                        p["shares"] * float(todays[t]["Open"] if t in todays and pd.notna(todays[t]["Open"]) else p["entry"])
                        for t, p in positions.items()
                    )
                    target_weight = min(max_position_weight, 1.0 / max_positions)
                    target_dollars = min(current_equity * target_weight, cash / (1 + cost_rate))
                    if target_dollars < 100:
                        continue
                    buy_price = open_price * (1 + cost_rate)
                    shares = math.floor(target_dollars / buy_price)
                    if shares <= 0:
                        continue
                    debit = shares * buy_price
                    if debit > cash:
                        shares = math.floor(cash / buy_price)
                        debit = shares * buy_price
                    if shares <= 0:
                        continue
                    cash -= debit
                    positions[ticker] = {
                        "shares": shares, "entry": buy_price, "entry_date": date,
                        "high_close": float(bar["Close"]),
                        "stop": buy_price - initial_stop_atr * float(row["ATR"]),
                        "entry_score": float(row["SCORE"])
                    }

        # Update trailing stop after today's close; it applies from next session.
        for ticker, pos in positions.items():
            bar = todays.get(ticker)
            if bar is not None and pd.notna(bar["Close"]) and pd.notna(bar["ATR"]):
                pos["high_close"] = max(pos["high_close"], float(bar["Close"]))
                pos["stop"] = max(pos["stop"], pos["high_close"] - trailing_stop_atr * float(bar["ATR"]))

        # End-of-day equity.
        market_value = 0.0
        for ticker, pos in positions.items():
            bar = todays.get(ticker)
            if bar is not None and pd.notna(bar["Close"]):
                market_value += pos["shares"] * float(bar["Close"])
            else:
                # Carry last available close for missing bar.
                prev = bars[ticker].loc[:date, "Close"].dropna()
                if not prev.empty:
                    market_value += pos["shares"] * float(prev.iloc[-1])
        equity = cash + market_value
        peak_equity = max(peak_equity, equity)
        dd = equity / peak_equity - 1 if peak_equity else 0
        if not halted and dd <= -drawdown_halt:
            pending_halt = True
        spy_price = benchmark_close.loc[date] if date in benchmark_close.index else np.nan
        spy_equity = spy_shares * spy_price if pd.notna(spy_price) else np.nan
        equity_rows.append({
            "Date": date, "Equity": equity, "Cash": cash, "MarketValue": market_value,
            "Positions": len(positions), "Drawdown": dd, "SPY": spy_equity,
            "Exposure": market_value / equity if equity > 0 else 0,
            "Halted": halted
        })

    equity_df = pd.DataFrame(equity_rows).set_index("Date")
    trades_df = pd.DataFrame(trade_rows)
    # Close any remaining positions at last available close for trade statistics only.
    if not equity_df.empty:
        final_date = equity_df.index[-1]
        for ticker in list(positions):
            pos = positions.pop(ticker)
            last = bars[ticker].loc[:final_date, "Close"].dropna()
            if not last.empty:
                fill = float(last.iloc[-1]) * (1 - cost_rate)
                trade_rows.append(_trade_record(ticker, pos, final_date, fill, "END_OF_TEST"))
        trades_df = pd.DataFrame(trade_rows)
    return equity_df, trades_df

def _trade_record(ticker, pos, exit_date, exit_price, reason):
    pnl = (exit_price - pos["entry"]) * pos["shares"]
    return {
        "Ticker": ticker, "EntryDate": pos["entry_date"], "ExitDate": exit_date,
        "EntryPrice": pos["entry"], "ExitPrice": exit_price, "Shares": pos["shares"],
        "PnL": pnl, "ReturnPct": (exit_price / pos["entry"] - 1) * 100,
        "EntryScore": pos.get("entry_score", np.nan), "ExitReason": reason
    }
