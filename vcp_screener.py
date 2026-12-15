import json
import math
import os
import time
from datetime import datetime, timezone
import urllib.request
import io
import pandas as pd
import numpy as np
import yfinance as yf


def get_us_universe_tickers():
    """
    從穩定開源數據源獲取 S&P 500 + Nasdaq 100 + S&P 400 MidCap 成分股（永不觸發 Wikipedia 403）
    """
    headers = {"User-Agent": "Mozilla/5.0"}
    ticker_indices = {}

    def add_ticker(sym, index_name):
        clean = str(sym).strip().replace(".", "-").upper()
        if not clean or clean in ("NAN", "NONE", "SYMBOL", "TICKER"):
            return
        if all(c.isalpha() or c == "-" for c in clean) and len(clean) <= 6:
            ticker_indices.setdefault(clean, set()).add(index_name)

    # 1. S&P 500 (DataHub GitHub Mirror — 100% 穩定)
    try:
        req = urllib.request.Request(
            "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv",
            headers=headers
        )
        csv_text = urllib.request.urlopen(req, timeout=15).read().decode("utf-8")
        df_sp500 = pd.read_csv(io.StringIO(csv_text))
        for sym in df_sp500["Symbol"]:
            add_ticker(sym, "SP500")
        print(f"[OK] S&P 500 載入成功: {len(df_sp500)} 隻")
    except Exception as e:
        print(f"[WARN] S&P 500 CSV 載入失敗: {e}")

    # 2. Nasdaq 100 (GitHub Mirror)
    try:
        req = urllib.request.Request(
            "https://raw.githubusercontent.com/Gary-Strauss/NASDAQ100_Constituents/main/nasdaq100_constituents.csv",
            headers=headers
        )
        csv_text = urllib.request.urlopen(req, timeout=15).read().decode("utf-8")
        df_ndx = pd.read_csv(io.StringIO(csv_text))
        col = "Ticker" if "Ticker" in df_ndx.columns else df_ndx.columns[0]
        for sym in df_ndx[col]:
            add_ticker(sym, "NDX100")
        print(f"[OK] Nasdaq 100 載入成功: {len(df_ndx)} 隻")
    except Exception as e:
        print(f"[WARN] Nasdaq 100 CSV 載入失敗: {e}")

    # 3. S&P 400 MidCap (GitHub Mirror)
    try:
        req = urllib.request.Request(
            "https://raw.githubusercontent.com/datasets/s-and-p-400-companies/main/data/constituents.csv",
            headers=headers
        )
        csv_text = urllib.request.urlopen(req, timeout=15).read().decode("utf-8")
        df_sp400 = pd.read_csv(io.StringIO(csv_text))
        for sym in df_sp400["Symbol"]:
            add_ticker(sym, "SP400")
        print(f"[OK] S&P 400 MidCap 載入成功: {len(df_sp400)} 隻")
    except Exception as e:
        print(f"[WARN] S&P 400 CSV 載入失敗: {e}")

    # 4. 額外補充高動能成長股與中型黑馬（確保即使某個源暫時斷線仍有龐大股池）
    extra_growth = [
        "NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "AVGO", "TSLA", "NFLX", "COST",
        "AMD", "PLTR", "CRWD", "PANW", "NOW", "ANET", "MELI", "ISRG", "AXON", "FICO",
        "DECK", "URI", "PH", "GE", "GEV", "VST", "CEG", "NRG", "PWR", "EME",
        "FIX", "CLS", "SMCI", "ARM", "MRVL", "MU", "KLAC", "LRCX", "AMAT", "SNPS",
        "CDNS", "FTNT", "ZS", "NET", "DDOG", "MDB", "SNOW", "APP", "TTD", "DUOL",
        "SHOP", "UBER", "DASH", "ABNB", "BKNG", "RCL", "CCL", "UAL", "DAL", "EXPE",
        "SPOT", "ROKU", "AFRM", "SOFI", "HOOD", "COIN", "IBKR", "GS", "JPM", "MS",
        "AXP", "V", "MA", "KKR", "APO", "BX", "ARES", "BLK", "PGR", "CB",
        "LLY", "NVO", "VRTX", "REGN", "AMGN", "BSX", "SYK", "EW", "DXCM", "PODD",
        "HIMS", "TMDX", "NTRA", "EXAS", "ALNY", "ARGX", "INSM", "UTHR", "NBIX", "HALO",
        "CAT", "DE", "ETN", "TT", "CARR", "IR", "ROK", "AME", "HUBB", "VRT",
        "MOD", "AAON", "WAB", "ODFL", "SAIA", "XPO", "JBHT", "CSX", "UNP", "NSC",
        "HD", "LOW", "TJX", "ROST", "LULU", "ORLY", "AZO", "TSCO", "WMT", "TGT",
        "CMG", "CAVA", "SHAK", "WING", "DRI", "TXRH", "SBUX", "MCD", "YUM", "DPZ",
        "XOM", "CVX", "COP", "EOG", "FANG", "DVN", "OXY", "SLB", "HAL", "BKR",
        "TRGP", "OKE", "WMB", "KMI", "ET", "MPLX", "VLO", "MPC", "PSX", "TPL",
        "FCX", "NEM", "GOLD", "AEM", "WPM", "FNV", "SCCO", "AA", "CLF", "NUE",
        "STLD", "RS", "ATI", "CRS", "HWM", "TDG", "HEI", "TXT", "LMT", "NOC",
        "GD", "RTX", "LHX", "KTOS", "AVAV", "RKLB", "ASTS", "LUNR", "PL", "IOT"
    ]
    for sym in extra_growth:
        if sym not in ticker_indices:
            add_ticker(sym, "GROWTH")

    return ticker_indices


def evaluate_technical_vcp(df, spy_ret_3m, spy_ret_6m):
    if df is None or df.empty or len(df) < 210:
        return None

    # 兼容 MultiIndex 欄位
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(-1)

    if not all(col in df.columns for col in ["Close", "High", "Low", "Volume"]):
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
                if len(batch) == 1:
                    sub_df = data
                elif isinstance(data.columns, pd.MultiIndex) and sym in data.columns.get_level_values(0):
                    sub_df = data[sym]
                else:
                    continue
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
    for item in candidates[:75]:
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
        time.sleep(0.25)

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
