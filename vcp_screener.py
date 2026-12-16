import json
import math
import os
import time
import traceback
from datetime import datetime, timezone
import urllib.request
import pandas as pd
import numpy as np
import yfinance as yf


def extract_series(df, col_name):
    """安全從 DataFrame（兼容單層與 MultiIndex）提取 1D 數值 Series"""
    if df is None or df.empty:
        return pd.Series(dtype=float)
    if isinstance(df.columns, pd.MultiIndex):
        if col_name in df.columns.get_level_values(0):
            s = df[col_name]
        elif col_name in df.columns.get_level_values(-1):
            s = df.xs(col_name, axis=1, level=-1)
        else:
            return pd.Series(dtype=float)
    else:
        if col_name not in df.columns:
            return pd.Series(dtype=float)
        s = df[col_name]

    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return pd.to_numeric(s, errors="coerce").dropna()


def extract_ticker_df(batch_df, sym, is_single):
    """安全從批量下載結果提取單隻股票嘅 OHLCV DataFrame"""
    if batch_df is None or batch_df.empty:
        return None
    if is_single:
        sub = batch_df.copy()
        if isinstance(sub.columns, pd.MultiIndex):
            sub.columns = sub.columns.get_level_values(0)
        return sub

    if isinstance(batch_df.columns, pd.MultiIndex):
        lvl0 = batch_df.columns.get_level_values(0)
        lvl1 = batch_df.columns.get_level_values(-1)
        if sym in lvl0:
            return batch_df[sym].copy()
        if sym in lvl1:
            return batch_df.xs(sym, axis=1, level=-1).copy()
    return None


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
    symbols = ["SPY"] + [e["ticker"] for e in SECTOR_THEME_ETFS]
    results = []
    try:
        df_all = yf.download(symbols, period="1y", interval="1d", group_by="ticker", progress=False, auto_adjust=True, threads=True)
        spy_sub = extract_ticker_df(df_all, "SPY", False)
        spy_c = extract_series(spy_sub, "Close")
        if len(spy_c) < 130:
            return []

        for item in SECTOR_THEME_ETFS:
            sym = item["ticker"]
            try:
                sub = extract_ticker_df(df_all, sym, False)
                c = extract_series(sub, "Close")
                if len(c) < 130:
                    continue

                aligned = pd.concat([c.rename("etf"), spy_c.rename("spy")], axis=1).dropna()
                if len(aligned) < 130:
                    continue
                rs_line = aligned["etf"] / aligned["spy"]

                alpha_1w = float(((aligned["etf"].iloc[-1] / aligned["etf"].iloc[-6]) - (aligned["spy"].iloc[-1] / aligned["spy"].iloc[-6])) * 100)
                alpha_1m = float(((aligned["etf"].iloc[-1] / aligned["etf"].iloc[-21]) - (aligned["spy"].iloc[-1] / aligned["spy"].iloc[-21])) * 100)
                alpha_3m = float(((aligned["etf"].iloc[-1] / aligned["etf"].iloc[-64]) - (aligned["spy"].iloc[-1] / aligned["spy"].iloc[-64])) * 100)

                rs_ma50 = float(rs_line.rolling(50).mean().iloc[-1])
                rs_ma10 = float(rs_line.rolling(10).mean().iloc[-1])
                rs_ma10_prev5 = float(rs_line.rolling(10).mean().iloc[-6])

                rs_ratio = 100.0 + (alpha_3m * 0.45 + alpha_1m * 0.35 + alpha_1w * 0.20) * 0.55
                slope_now = (rs_ma10 / rs_ma50 - 1.0) * 100 if rs_ma50 > 0 else 0.0
                slope_prev = (rs_ma10_prev5 / rs_ma50 - 1.0) * 100 if rs_ma50 > 0 else 0.0
                rs_momentum = 100.0 + (slope_now * 0.6 + (slope_now - slope_prev) * 1.8)

                if rs_ratio >= 100.0 and rs_momentum >= 100.0:
                    quadrant, quad_label = "Leading", "🟢 Leading 領先"
                elif rs_ratio < 100.0 and rs_momentum >= 100.0:
                    quadrant, quad_label = "Improving", "🔵 Improving 轉強"
                elif rs_ratio >= 100.0 and rs_momentum < 100.0:
                    quadrant, quad_label = "Weakening", "🟡 Weakening 轉弱"
                else:
                    quadrant, quad_label = "Lagging", "🔴 Lagging 落後"

                composite_rs = round((rs_ratio - 100.0) * 0.65 + (rs_momentum - 100.0) * 0.35, 2)
                results.append({
                    "ticker": sym,
                    "name": item["name"],
                    "group": item["group"],
                    "sectors": item["sectors"],
                    "quadrant": quadrant,
                    "quadLabel": quad_label,
                    "rsRatio": round(rs_ratio, 2),
                    "rsMomentum": round(rs_momentum, 2),
                    "compositeRs": composite_rs,
                    "alpha1W": round(alpha_1w, 2),
                    "alpha1M": round(alpha_1m, 2),
                    "alpha3M": round(alpha_3m, 2)
                })
            except Exception:
                continue
    except Exception as e:
        print(f"[WARN] ETF 輪動引擎異常: {e}")

    quad_rank = {"Leading": 4, "Improving": 3, "Weakening": 2, "Lagging": 1}
    results.sort(key=lambda x: (quad_rank.get(x["quadrant"], 0), x["compositeRs"]), reverse=True)
    return results


# ==================== 2. 10 大領先宏觀、市寬與信用利差引擎 ====================
def fetch_fred_latest_value(series_id):
    try:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        raw = urllib.request.urlopen(req, timeout=12).read().decode("utf-8", errors="ignore")
        lines = [ln.strip() for ln in raw.splitlines() if "," in ln and not ln.startswith("DATE")]
        valid_vals = []
        for ln in reversed(lines[-30:]):
            parts = ln.split(",")
            if len(parts) >= 2 and parts[1] not in ("", "."):
                valid_vals.append((parts[0], float(parts[1])))
                if len(valid_vals) >= 6:
                    break
        if valid_vals:
            latest_date, latest_val = valid_vals[0]
            prev_val = valid_vals[-1][1] if len(valid_vals) > 1 else latest_val
            return round(latest_val, 2), round(latest_val - prev_val, 2), latest_date
    except Exception as e:
        print(f"[WARN] FRED {series_id} 讀取略過: {e}")
    return None, None, None


def fetch_cnn_fear_and_greed():
    try:
        url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
            "Accept": "application/json"
        })
        raw = urllib.request.urlopen(req, timeout=10).read().decode("utf-8")
        data = json.loads(raw)
        fg = data.get("fear_and_greed", {})
        score = fg.get("score")
        rating = fg.get("rating")
        if score is not None:
            return round(float(score), 1), str(rating).title()
    except Exception:
        pass
    return None, None


def build_macro_and_breadth_report(breadth_stats):
    vix_val, vix3m_val, vix_term_ratio = None, None, None
    rsp_spy_bull, sphb_splv_bull = True, True
    spy50, spy200, qqq50 = True, True, True

    try:
        m_df = yf.download(["SPY", "QQQ", "RSP", "SPHB", "SPLV", "^VIX", "^VIX3M"], period="1y", interval="1d", group_by="ticker", progress=False, auto_adjust=True)

        spy_c = extract_series(extract_ticker_df(m_df, "SPY", False), "Close")
        qqq_c = extract_series(extract_ticker_df(m_df, "QQQ", False), "Close")
        rsp_c = extract_series(extract_ticker_df(m_df, "RSP", False), "Close")
        sphb_c = extract_series(extract_ticker_df(m_df, "SPHB", False), "Close")
        splv_c = extract_series(extract_ticker_df(m_df, "SPLV", False), "Close")
        vix_c = extract_series(extract_ticker_df(m_df, "^VIX", False), "Close")
        vix3m_c = extract_series(extract_ticker_df(m_df, "^VIX3M", False), "Close")

        if len(spy_c) >= 200:
            spy50 = bool(float(spy_c.
