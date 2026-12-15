import json
import math
import os
import time
from datetime import datetime, timezone
import urllib.request
import pandas as pd
import numpy as np
import yfinance as yf


def get_us_all_tradable_tickers():
    """
    從 NASDAQ 官方 Trader 伺服器及 S&P 500 官方鏡像獲取全美 NYSE + NASDAQ 普通股，
    排除 ETF、權證、優先股，確保涵蓋所有 Mid-Cap ($2B+) 及 Large-Cap 股票
    """
    headers = {"User-Agent": "Mozilla/5.0"}
    sp500_set = set()
    all_tickers = set()

    # 1. 標記 S&P 500 成分股
    try:
        req = urllib.request.Request(
            "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv",
            headers=headers
        )
        csv_text = urllib.request.urlopen(req, timeout=15).read().decode("utf-8")
        for line in csv_text.splitlines()[1:]:
            parts = line.split(",")
            if parts and parts[0]:
                sym = parts[0].strip().replace(".", "-").upper()
                sp500_set.add(sym)
                all_tickers.add(sym)
    except Exception as e:
        print(f"[WARN] S&P 500 標記讀取略過: {e}")

    # 2. NASDAQ 官方全美上市股票清單 (nasdaqlisted.txt + otherlisted.txt)
    official_urls = [
        ("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", "Symbol", "ETF", "Test Issue"),
        ("https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt", "ACT Symbol", "ETF", "Test Issue"),
    ]
    for url, sym_col, etf_col, test_col in official_urls:
        try:
            req = urllib.request.Request(url, headers=headers)
            raw = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", errors="ignore")
            lines = [ln.strip() for ln in raw.splitlines() if "|" in ln and not ln.startswith("File Creation Time")]
            if len(lines) > 10:
                cols = lines[0].split("|")
                idx_sym = cols.index(sym_col)
                idx_etf = cols.index(etf_col) if etf_col in cols else -1
                idx_test = cols.index(test_col) if test_col in cols else -1
                for row in lines[1:]:
                    parts = row.split("|")
                    if len(parts) <= idx_sym:
                        continue
                    if idx_etf >= 0 and len(parts) > idx_etf and parts[idx_etf] == "Y":
                        continue
                    if idx_test >= 0 and len(parts) > idx_test and parts[idx_test] == "Y":
                        continue
                    sym = parts[idx_sym].strip().replace(".", "-").upper()
                    # 只保留純字母普通股（排除權證 W/R/P/U 等特殊後綴）
                    if sym.isalpha() and 1 <= len(sym) <= 5:
                        all_tickers.add(sym)
        except Exception as e:
            print(f"[WARN] 官方股票列表讀取失敗 ({url}): {e}")

    print(f"[INFO] 原始全美普通股數量: {len(all_tickers)} 隻")
    return sorted(list(all_tickers)), sp500_set


def evaluate_stock(df, spy_ret_3m, spy_ret_6m):
    """
    評估 Stage 2 上升趨勢 + VCP 波動率收縮 + 成交量萎縮 + 相對強度
    """
    if df is None or df.empty or len(df) < 205:
        return None

    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(-1)

    if not all(col in df.columns for col in ["Close", "High", "Low", "Volume"]):
        return None

    close = df["Close"].dropna()
    high = df["High"].dropna()
    low = df["Low"].dropna()
    vol = df["Volume"].dropna()

    if len(close) < 205:
        return None

    cur_close = float(close.iloc[-1])
    avg_vol_50 = float(vol.tail(50).mean())
    avg_dollar_vol = cur_close * avg_vol_50

    # 流動性與 Mid-Cap+ 門檻：股價 > $15、50日均量 > 15萬股、日均成交額 > $25M（自動剔除細價股與微盤股）
    if cur_close < 15.0 or avg_vol_50 < 150_000 or avg_dollar_vol < 25_000_000:
        return None

    sma50 = float(close.rolling(50).mean().iloc[-1])
    sma150 = float(close.rolling(150).mean().iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1])
    sma200_20d_ago = float(close.rolling(200).mean().iloc[-21])

    high_52w = float(high.tail(252).max())
    low_52w = float(low.tail(252).min())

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

    # 相對強度 RS Alpha (vs SPY)
    ret_3m = (cur_close / float(close.iloc[-63])) - 1.0 if len(close) >= 64 else 0.0
    ret_6m = (cur_close / float(close.iloc[-126])) - 1.0 if len(close) >= 127 else 0.0
    rs_alpha = ((ret_3m - spy_ret_3m) * 0.6 + (ret_6m - spy_ret_6m) * 0.4) * 100

    if rs_alpha < 0:
        return None

    # VCP 波動率收縮與成交量萎縮指標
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

    is_strict_vcp = (contraction_ratio <= 0.85 and range_10d_pct <= 0.16)

    pivot_price = round(float(high.tail(10).max()), 2)
    stop_loss = round(float(low.tail(10).min()) * 0.995, 2)
    stop_dist_pct = round(((pivot_price - stop_loss) / pivot_price) * 100, 2) if pivot_price > 0 else 0

    score = 50
    if contraction_ratio < 0.60:
        score += 15
    elif contraction_ratio < 0.78:
        score += 10
    if vdu_ratio < 0.75:
        score += 15
    elif vdu_ratio < 0.90:
        score += 8
    if stop_dist_pct <= 7.0:
        score += 10
    if rs_alpha >= 15:
        score += 10

    return {
        "price": round(cur_close, 2),
        "pivotPrice": pivot_price,
        "stopLoss": stop_loss,
        "stopDistPct": stop_dist_pct,
        "contractionRatio": round(contraction_ratio, 2),
        "range10dPct": round(range_10d_pct * 100, 2),
        "vduRatio": round(vdu_ratio, 2),
        "rsAlpha": round(rs_alpha, 1),
        "isStrictVCP": bool(is_strict_vcp),
        "vcpScore": min(100, score)
    }


def fetch_fundamentals_and_earnings(ticker):
    info_data = {
        "companyName": ticker,
        "sector": "Unknown",
        "marketCapB": None,
        "epsGrowthYoY": None,
        "revGrowthYoY": None,
        "daysToEarnings": None,
        "nextEarningsDate": None,
        "earningsSafe": True
    }
    try:
        tk = yf.Ticker(ticker)
        inf = tk.info or {}
        info_data["companyName"] = inf.get("shortName") or inf.get("longName") or ticker
        info_data["sector"] = inf.get("sector") or "Unknown"

        mc = inf.get("marketCap")
        if mc and mc > 0:
            info_data["marketCapB"] = round(float(mc) / 1e9, 1)

        eg = inf.get("earningsQuarterlyGrowth")
        if eg is not None and not math.isnan(float(eg)):
            info_data["epsGrowthYoY"] = round(float(eg) * 100, 1)

        rg = inf.get("revenueGrowth")
        if rg is not None and not math.isnan(float(rg)):
            info_data["revGrowthYoY"] = round(float(rg) * 100, 1)

        cal = tk.calendar
        if isinstance(cal, dict) and "Earnings Date" in cal and len(cal["Earnings Date"]) > 0:
            ed = cal["Earnings Date"][0]
            if hasattr(ed, "strftime"):
                info_data["nextEarningsDate"] = ed.strftime("%Y-%m-%d")
                days_diff = (ed - datetime.now().date()).days
                info_data["daysToEarnings"] = int(days_diff)
                if 0 <= days_diff <= 14:
                    info_data["earningsSafe"] = False
    except Exception:
        pass
    return info_data


def run_screener():
    print("=== US All-Market Stage 2 & VCP Screener ===")
    all_tickers, sp500_set = get_us_all_tradable_tickers()

    spy_df = yf.download("SPY", period="1y", interval="1d", progress=False, auto_adjust=True)
    if isinstance(spy_df.columns, pd.MultiIndex):
        spy_df.columns = spy_df.columns.get_level_values(0)
    spy_close = spy_df["Close"].dropna()
    spy_ret_3m = (float(spy_close.iloc[-1]) / float(spy_close.iloc[-63])) - 1.0
    spy_ret_6m = (float(spy_close.iloc[-1]) / float(spy_close.iloc[-126])) - 1.0

    batch_size = 200
    liquid_scanned = 0
    candidates = []

    for i in range(0, len(all_tickers), batch_size):
        batch = all_tickers[i:i + batch_size]
        print(f"掃描進度 [{i + 1} - {min(i + batch_size, len(all_tickers))} / {len(all_tickers)}]...")
        try:
            data = yf.download(batch, period="1y", interval="1d", group_by="ticker", progress=False, auto_adjust=True, threads=True)
        except Exception:
            continue

        for sym in batch:
            try:
                if len(batch) == 1:
                    sub_df = data
                elif isinstance(data.columns, pd.MultiIndex) and sym in data.columns.get_level_values(0):
                    sub_df = data[sym]
                else:
                    continue

                if sub_df is not None and len(sub_df.dropna()) >= 205:
                    liquid_scanned += 1

                res = evaluate_stock(sub_df, spy_ret_3m, spy_ret_6m)
                if res:
                    candidates.append({
                        "ticker": sym,
                        "inSP500": sym in sp500_set,
                        **res
                    })
            except Exception:
                continue
        time.sleep(0.6)

    print(f"有效日線股票: {liquid_scanned} 隻 | 通過 Stage 2 強勢趨勢: {len(candidates)} 隻")

    # 優先排序：Strict VCP 排前，其次 VCP 評分與 RS 強度，取前 90 隻抓財報與市值
    candidates.sort(key=lambda x: (x["isStrictVCP"], x["vcpScore"], x["rsAlpha"]), reverse=True)
    enriched = []
    for item in candidates[:90]:
        fund = fetch_fundamentals_and_earnings(item["ticker"])
        merged = {**item, **fund}

        # 過濾掉市值低於 $2B 的微盤股（對齊 Finviz +Mid over $2bln）
        if merged["marketCapB"] is not None and merged["marketCapB"] < 2.0:
            continue

        eps_ok = (merged["epsGrowthYoY"] is not None and merged["epsGrowthYoY"] >= 20)
        rev_ok = (merged["revGrowthYoY"] is not None and merged["revGrowthYoY"] >= 15)
        if merged["isStrictVCP"] and merged["vcpScore"] >= 80 and eps_ok and rev_ok and merged["earningsSafe"]:
            merged["grade"] = "A+"
        elif merged["vcpScore"] >= 70 and (eps_ok or rev_ok):
            merged["grade"] = "A"
        else:
            merged["grade"] = "B"

        enriched.append(merged)
        time.sleep(0.2)

    grade_rank = {"A+": 3, "A": 2, "B": 1}
    enriched.sort(key=lambda x: (grade_rank.get(x["grade"], 0), x["isStrictVCP"], x["vcpScore"], x["rsAlpha"]), reverse=True)

    output = {
        "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "universeCount": liquid_scanned,
        "matchedCount": len(enriched),
        "candidates": enriched
    }

    with open("vcp_signals.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"完成！已輸出 {len(enriched)} 隻 Mid-Cap+ ($2B+) 候選股至 {os.path.abspath('vcp_signals.json')}")


if __name__ == "__main__":
    run_screener()
