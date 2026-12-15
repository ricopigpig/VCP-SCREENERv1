import json
import math
import time
from datetime import datetime, timezone
import urllib.request
import pandas as pd
import numpy as np
import yfinance as yf


def get_sp500_and_nasdaq100_tickers():
    """
    從 Wikipedia 動態獲取最新 S&P 500 及 Nasdaq 100 成分股，自動去重並轉換為 Yahoo Finance 格式
    """
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    tickers = set()

    # 1. S&P 500
    try:
        req = urllib.request.Request("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=headers)
        html = urllib.request.urlopen(req, timeout=15).read().decode("utf-8")
        sp500_df = pd.read_html(html)[0]
        for sym in sp500_df["Symbol"].astype(str):
            tickers.add(sym.strip().replace(".", "-"))
    except Exception as e:
        print(f"[WARN] 獲取 S&P 500 名單失敗: {e}")

    # 2. Nasdaq 100
    try:
        req = urllib.request.Request("https://en.wikipedia.org/wiki/Nasdaq-100", headers=headers)
        html = urllib.request.urlopen(req, timeout=15).read().decode("utf-8")
        tables = pd.read_html(html)
        for tbl in tables:
            for col in ["Ticker", "Symbol"]:
                if col in tbl.columns:
                    for sym in tbl[col].astype(str):
                        clean = sym.strip().replace(".", "-")
                        if clean.isalpha() or "-" in clean:
                            tickers.add(clean)
                    break
    except Exception as e:
        print(f"[WARN] 獲取 Nasdaq 100 名單失敗: {e}")

    # 保底核心股池（防止網路異常時名單為空）
    if len(tickers) < 50:
        tickers.update([
            "NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "AVGO", "TSLA",
            "NFLX", "COST", "AMD", "PLTR", "CRWD", "PANW", "NOW", "ANET",
            "MELI", "ISRG", "AXON", "FICO", "DECK", "URI", "PH", "GE"
        ])

    return sorted(list(tickers))


def evaluate_technical_vcp(df, spy_ret_3m, spy_ret_6m):
    """
    Mark Minervini Stage 2 趨勢模板 + VCP 波動率收縮 + 成交量萎縮 (VDU)
    """
    if df is None or len(df) < 210:
        return None

    close = df["Close"].dropna()
    high = df["High"].dropna()
    low = df["Low"].dropna()
    vol = df["Volume"].dropna()

    if len(close) < 210:
        return None

    cur_close = float(close.iloc[-1])
    sma50 = float(close.rolling(50).mean().iloc[-1])
    sma150 = float(close.rolling(150).mean().iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1])
    sma200_20d_ago = float(close.rolling(200).mean().iloc[-21])

    high_52w = float(high.tail(252).max())
    low_52w = float(low.tail(252).min())

    # 流動性過濾：股價 > $12 且 50 日均成交額 > $25M
    avg_vol_50 = float(vol.tail(50).mean())
    avg_dollar_vol = cur_close * avg_vol_50
    if cur_close < 12.0 or avg_dollar_vol < 25_000_000:
        return None

    # Stage 2 Trend Template 條件
    c1 = cur_close > sma150 and cur_close > sma200
    c2 = sma150 > sma200
    c3 = sma200 > sma200_20d_ago
    c4 = sma50 > sma150 and sma50 > sma200
    c5 = cur_close > sma50
    c6 = cur_close >= low_52w * 1.30
    c7 = cur_close >= high_52w * 0.75

    if not (c1 and c2 and c3 and c4 and c5 and c6 and c7):
        return None

    # VCP 波動率收縮計算 (Contraction & Tightness)
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs()
    ], axis=1).max(axis=1)

    atr10_pct = float(tr.tail(10).mean() / cur_close)
    atr50_pct = float(tr.tail(50).mean() / cur_close)
    contraction_ratio = atr10_pct / atr50_pct if atr50_pct > 0 else 1.0

    # 近 10 日最高至最低箱體緊湊度 (Tight Range %)
    range_10d_pct = float((high.tail(10).max() - low.tail(10).min()) / cur_close)

    # 成交量萎縮 (Volume Dry-Up: 近 5 日均量 vs 50 日均量)
    avg_vol
