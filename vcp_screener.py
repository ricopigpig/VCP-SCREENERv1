import json
import math
import os
import time
from datetime import datetime, timezone
import urllib.request
import pandas as pd
import numpy as np
import yfinance as yf


def get_us_universe_tickers():
    """
    動態獲取 S&P 500 + Nasdaq 100 + S&P 400 MidCap 成分股，去重並記錄所屬指數標籤
    """
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    ticker_indices = {}

    def add_ticker(sym, index_name):
        clean = str(sym).strip().replace(".", "-")
        if not clean or clean == "nan":
            return
        if all(c.isalpha() or c == "-" for c in clean) and len(clean) <= 6:
            ticker_indices.setdefault(clean, set()).add(index_name)

    # 1. S&P 500 (Large Cap)
    try:
        req = urllib.request.Request("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=headers)
        html = urllib.request.urlopen(req, timeout=15).read().decode("utf-8")
        sp500_df = pd.read_html(html)[0]
        for sym in sp500_df["Symbol"]:
            add_ticker(sym, "SP500")
    except Exception as e:
        print(f"[WARN] 獲取 S&P 500 失敗: {e}")

    # 2. Nasdaq 100 (Tech & Growth Leaders)
    try:
        req = urllib.request.Request("https://en.wikipedia.org/wiki/Nasdaq-100", headers=headers)
        html = urllib.request.urlopen(req, timeout=15).read().decode("utf-8")
        for tbl in pd.read_html(html):
            for col in ["Ticker", "Symbol"]:
                if col in tbl.columns:
                    for sym in tbl[col]:
                        add_ticker(sym, "NDX100")
                    break
    except Exception as e:
        print(f"[WARN] 獲取 Nasdaq 100 失敗: {e}")

    # 3. S&P 400 MidCap (中型黑馬成長股)
    try:
        req = urllib.request.Request("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies", headers=headers)
        html = urllib.request.urlopen(req, timeout=15).read().decode("utf-8")
        for tbl in pd.read_html(html):
            for col in ["Symbol", "Ticker"]:
                if col in tbl.columns and len(tbl) > 100:
                    for sym in tbl[col]:
                        add_ticker(sym, "SP400")
                    break
    except Exception as e:
        print(f"[WARN] 獲取 S&P 400 MidCap 失敗: {e}")

    if len(ticker_indices) < 50:
        for s in ["NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "AVGO", "TSLA", "PLTR", "CRWD", "ANET"]:
            add_ticker(s, "SP500")

    return ticker_indices


def evaluate_technical_vcp(df, spy_ret_3m, spy_ret_6m):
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

    # 流動性過濾：股價 > $12 且 50 日均成交額 > $20M
    avg_vol_50 = float(vol.tail(50).mean())
    avg_dollar_vol = cur_close * avg_vol_50
    if cur_close < 12.0 or avg_dollar_vol < 20_000_000:
        return None

    # Mark Minervini Stage 2 Trend Template
    c1 = cur_close > sma150 and cur_close > sma200
    c2 = sma150 > sma200
    c3 = sma200 > sma200_20d_ago
    c4 = sma50 > sma150 and sma50 > sma200
    c5 = cur_close > sma50
    c6 = cur_close >= low_52w * 1.30
    c7 = cur_close >= high_52w * 0.75

    if not (c1 and c2 and c3 and c4 and c5 and c6 and c7):
        return None

    # VCP 波動率收縮計算
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs()
    ], axis=1).max(axis=1)

    atr10_pct = float(tr.tail(10).mean() / cur_close)
    atr50_pct = float(tr.tail(50).mean() / cur_close)
    contraction_ratio = atr10_pct / atr50_pct if atr50_pct > 0 else 1.0

    range_10d_pct = float((high.tail(10).max() - low.tail(10).min()) / cur_close)
    avg_vol_5 = float(vol.tail(5).mean())
    vdu_ratio = avg_vol_5 / avg_vol_50 if avg_vol_50 > 0 else 1.0

    # 放寬少少 VCP 收縮門檻以捕捉更多中型股形態 (<= 0.82, 箱體 <= 16%)
    if contraction_ratio > 0.82 or range_10d_pct > 0.16:
        return None

    ret_3m = (cur_close / float(close.iloc[-63])) - 1.0 if len(close) >= 64 else 0.0
    ret_6m = (cur_close / float(close.iloc[-126])) - 1.0 if len(close) >= 127 else 0.0
    rs_alpha = ((ret_3m - spy_ret_3m) * 0.6 + (ret_6m - spy_ret_6m) * 0.4) * 100

    if rs_alpha < 0:
        return None

    pivot_price = round(float(high.tail(10).max()), 2)
    stop_loss = round(float(low.tail(10).min()) * 0.995, 2)
    stop_dist_pct = round(((pivot_price - stop_loss) / pivot_price) * 100, 2) if pivot_price > 0 else 0

    score = 50
    if contraction_ratio < 0.55:
        score += 15
    elif contraction_ratio < 0.68:
        score += 10
    if vdu_ratio < 0.70:
        score += 15
    elif vdu_ratio < 0.85:
        score += 8
    if stop_dist_pct <= 6.5:
        score += 10
    if rs_alpha >= 15:
        score += 10

    return {
        "price": round(cur_close, 2),
        "pivotPrice": pivot_price,
        "stopLoss": stop_loss,
        "stopDistPct": stop_dist_pct,
        "pctFrom52wHigh": round(((cur_close / high_52w) - 1.0) * 100, 2),
        "pctAbove52wLow": round(((cur_close / low_52w) - 1.0) * 100, 2),
        "contractionRatio": round(contraction_ratio, 2),
        "range10dPct": round(range_10d_pct * 100, 2),
        "vduRatio": round(vdu_ratio, 2),
        "rsAlpha": round(rs_alpha, 1),
        "vcpScore": min(100, score)
    }


def fetch_fundamentals_and_earnings(ticker):
    info_data = {
        "companyName": ticker,
        "sector": "Unknown",
        "epsGrowthYoY": None,
        "revGrowthYoY": None,
        "roePct": None,
        "daysToEarnings": None,
        "nextEarningsDate": None,
        "earningsSafe": True
    }
    try:
        tk = yf.Ticker(ticker)
        inf = tk.info or {}
        info_data["companyName"] = inf.get("shortName") or inf.get("longName") or ticker
        info_data["sector"] = inf.get("sector") or "Unknown"

        eg = inf.get("earningsQuarterlyGrowth")
        if eg is not None and not math.isnan(float(eg)):
            info_data["epsGrowthYoY"] = round(float(eg) * 100, 1)

        rg = inf.get("revenueGrowth")
        if rg is not None and not math.isnan(float(rg)):
            info_data["revGrowthYoY"] = round(float(rg) * 100, 1)

        roe = inf.get("returnOnEquity")
        if roe is not None and not math.isnan(float(roe)):
            info_data["roePct"] = round(float(roe) * 100, 1)

        cal = tk.calendar
        if isinstance(cal, dict) and "Earnings Date" in cal and len(cal["Earnings Date"]) > 0:
            ed = cal["Earnings Date"][0]
            if hasattr(ed, "strftime"):
                ed_str = ed.strftime("%Y-%m-%d")
                info_data["nextEarningsDate"] = ed_str
                days_diff = (ed - datetime.now().date()).days
                info_data["daysToEarnings"] = int(days_diff)
                if 0 <= days_diff <= 14:
                    info_data["earningsSafe"] = False
    except Exception as e:
        print(f"[WARN] {ticker} 基本面抓取略過: {e}")

    return info_data


def run_screener():
    print("=== VCP Automated Screener (S&P 500 + Nasdaq 100 + S&P 400 MidCap) ===")
    ticker_indices = get_us_universe_tickers()
    tickers = sorted(list(ticker_indices.keys()))
    print(f"總掃描股票池數量: {len(tickers)} 隻")

    spy_df = yf.download("SPY", period="1y", interval="1d", progress=False, auto_adjust=True)
    if isinstance(spy_df.columns, pd.MultiIndex):
        spy_df.columns = spy_df.columns.get_level_values(0)
    spy_close = spy_df["Close"].dropna()
    spy_ret_3m = (float(spy_close.iloc[-1]) / float(spy_close.iloc[-63])) - 1.0
    spy_ret_6m = (float(spy_close.iloc[-1]) / float(spy_close.iloc[-126])) - 1.0

    batch_size = 100
    candidates = []

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        print(f"正在掃描技術形態 [{i + 1} - {min(i + batch_size, len(tickers))}]...")
        data = yf.download(batch, period="1y", interval="1d", group_by="ticker", progress=False, auto_adjust=True, threads=True)
        for sym in batch:
            try:
                sub_df = data[sym] if len(batch) > 1 else data
                tech = evaluate_technical_vcp(sub_df, spy_ret_3m, spy_ret_6m)
                if tech:
                    candidates.append({
                        "ticker": sym,
                        "indices": sorted(list(ticker_indices.get(sym, []))),
                        **tech
                    })
            except Exception:
                continue
        time.sleep(1.0)

    print(f"通過 Stage 2 + VCP 技術篩選候選股: {len(candidates)} 隻，開始抓取財報與業績日期...")

    candidates.sort(key=lambda x: (x["vcpScore"], x["rsAlpha"]), reverse=True)
    enriched = []
    for item in candidates[:65]:
        fund = fetch_fundamentals_and_earnings(item["ticker"])
        merged = {**item, **fund}

        eps_ok = (merged["epsGrowthYoY"] is not None and merged["epsGrowthYoY"] >= 20)
        rev_ok = (merged["revGrowthYoY"] is not None and merged["revGrowthYoY"] >= 15)
        if merged["vcpScore"] >= 80 and eps_ok and rev_ok and merged["earningsSafe"]:
            merged["grade"] = "A+"
        elif merged["vcpScore"] >= 70 and (eps_ok or rev_ok):
            merged["grade"] = "A"
        else:
            merged["grade"] = "B"

        enriched.append(merged)
        time.sleep(0.30)

    grade_rank = {"A+": 3, "A": 2, "B": 1}
    enriched.sort(key=lambda x: (grade_rank.get(x["grade"], 0), x["vcpScore"], x["rsAlpha"]), reverse=True)

    output = {
        "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "universeCount": len(tickers),
        "matchedCount": len(enriched),
        "candidates": enriched
    }

    with open("vcp_signals.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"完成！已輸出 {len(enriched)} 隻 VCP 候選股至 {os.path.abspath('vcp_signals.json')}")


if __name__ == "__main__":
    run_screener()
