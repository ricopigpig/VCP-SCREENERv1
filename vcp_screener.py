import json
import math
import os
import time
from datetime import datetime, timezone
import urllib.request
import pandas as pd
import numpy as np
import yfinance as yf


# ==================== 1. 板塊與主題 ETF 多時間框架領先雷達 ====================
SECTOR_THEME_ETFS = [
    {"ticker": "XLK", "name": "科技板塊", "group": "Sector", "sectors": ["Technology"]},
    {"ticker": "XLC", "name": "通訊服務", "group": "Sector", "sectors": ["Communication Services"]},
    {"ticker": "XLY", "name": "非必需消費", "group": "Sector", "sectors": ["Consumer Cyclical"]},
    {"ticker": "XLP", "name": "必需消費", "group": "Sector", "sectors": ["Consumer Defensive"]},
    {"ticker": "XLE", "name": "能源板塊", "group": "Sector", "sectors": ["Energy"]},
    {"ticker": "XLF", "name": "金融板塊", "group": "Sector", "sectors": ["Financial Services"]},
    {"ticker": "XLV", "name": "醫療保健", "group": "Sector", "sectors": ["Healthcare"]},
    {"ticker": "XLI", "name": "工業板塊", "group": "Sector", "sectors": ["Industrials"]},
    {"ticker": "XLB", "name": "基礎材料", "group": "Sector", "sectors": ["Basic Materials"]},
    {"ticker": "XLRE", "name": "房地產", "group": "Sector", "sectors": ["Real Estate"]},
    {"ticker": "XLU", "name": "公用事業", "group": "Sector", "sectors": ["Utilities"]},
    {"ticker": "SOXX", "name": "半導體芯片", "group": "Theme", "sectors": ["Technology"]},
    {"ticker": "CIBR", "name": "網絡安全", "group": "Theme", "sectors": ["Technology"]},
    {"ticker": "IGV", "name": "企業軟件", "group": "Theme", "sectors": ["Technology"]},
    {"ticker": "AIQ", "name": "AI 人工智能", "group": "Theme", "sectors": ["Technology", "Communication Services"]},
    {"ticker": "URA", "name": "鈾礦核能", "group": "Theme", "sectors": ["Energy", "Utilities", "Basic Materials"]},
    {"ticker": "TAN", "name": "太陽能清潔能源", "group": "Theme", "sectors": ["Technology", "Utilities"]},
    {"ticker": "ITA", "name": "航空國防軍工", "group": "Theme", "sectors": ["Industrials"]},
    {"ticker": "XBI", "name": "生物科技", "group": "Theme", "sectors": ["Healthcare"]},
    {"ticker": "FFTY", "name": "IBD 50 動能龍頭", "group": "Theme", "sectors": []},
    {"ticker": "ARKK", "name": "顛覆性創新", "group": "Theme", "sectors": ["Technology", "Healthcare"]},
    {"ticker": "IWM", "name": "羅素2000小型股", "group": "Macro", "sectors": []},
    {"ticker": "GLD", "name": "黃金貴金屬", "group": "Macro", "sectors": ["Basic Materials"]},
    {"ticker": "IBIT", "name": "比特幣現貨", "group": "Macro", "sectors": ["Financial Services"]},
    {"ticker": "KWEB", "name": "中概互聯網", "group": "Macro", "sectors": ["Consumer Cyclical", "Communication Services"]}
]


def analyze_etf_rotation_mtf():
    """
    多時間框架 ETF 相對輪動引擎 (取代純 Daily 雜訊)：
    - Weekly 主趨勢 (13週 / 65日相對強弱，權重 45%)
    - Swing 波段動能 (4週 / 20日相對強弱，權重 35%)
    - Short-term 加速度 (5日 / 10日 RS-Momentum 斜率，權重 20%)
    """
    symbols = ["SPY"] + [e["ticker"] for e in SECTOR_THEME_ETFS]
    results = []
    try:
        df_all = yf.download(symbols, period="1y", interval="1d", group_by="ticker", progress=False, auto_adjust=True, threads=True)
        spy_sub = df_all["SPY"] if isinstance(df_all.columns, pd.MultiIndex) else df_all
        spy_c = spy_sub["Close"].dropna()
        if len(spy_c) < 130:
            return []

        for item in SECTOR_THEME_ETFS:
            sym = item["ticker"]
            try:
                sub = df_all[sym] if isinstance(df_all.columns, pd.MultiIndex) and sym in df_all.columns.get_level_values(0) else None
                if sub is None:
                    continue
                c = sub["Close"].dropna()
                if len(c) < 130:
                    continue

                aligned = pd.concat([c.rename("etf"), spy_c.rename("spy")], axis=1).dropna()
                if len(aligned) < 130:
                    continue
                rs_line = aligned["etf"] / aligned["spy"]

                alpha_1w = ((aligned["etf"].iloc[-1] / aligned["etf"].iloc[-6]) - (aligned["spy"].iloc[-1] / aligned["spy"].iloc[-6])) * 100
                alpha_1m = ((aligned["etf"].iloc[-1] / aligned["etf"].iloc[-21]) - (aligned["spy"].iloc[-1] / aligned["spy"].iloc[-21])) * 100
                alpha_3m = ((aligned["etf"].iloc[-1] / aligned["etf"].iloc[-64]) - (aligned["spy"].iloc[-1] / aligned["spy"].iloc[-64])) * 100

                rs_ma50 = float(rs_line.rolling(50).mean().iloc[-1])
                rs_ma10 = float(rs_line.rolling(10).mean().iloc[-1])
                rs_ma10_prev5 = float(rs_line
