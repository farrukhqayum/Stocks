import re
import pandas as pd
import yfinance as yf

def clean_tickers(text):
    return list(dict.fromkeys(x for x in re.split(r"[\s,;]+", text.upper().strip())
                              if x and re.fullmatch(r"[A-Z0-9.\-^=]+", x)))

def download_prices(tickers, period="5y"):
    symbols = list(dict.fromkeys([*tickers, "SPY"]))
    raw = yf.download(symbols, period=period, interval="1d", auto_adjust=True,
                      group_by="ticker", progress=False, threads=True)
    if raw is None or raw.empty:
        raise ValueError("Yahoo Finance returned no data.")
    out = {}
    if isinstance(raw.columns, pd.MultiIndex):
        for s in symbols:
            if s in raw.columns.get_level_values(0):
                d = raw[s].copy()
                d.columns = [str(c).title() for c in d.columns]
                if all(c in d for c in ["Open","High","Low","Close","Volume"]):
                    out[s] = d[["Open","High","Low","Close","Volume"]].dropna(subset=["Close"])
    else:
        d = raw.copy()
        d.columns = [str(c).title() for c in d.columns]
        if len(symbols) == 1:
            out[symbols[0]] = d
    return out
