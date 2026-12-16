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
    從 NASDAQ 官方 Trader 伺服器及 S&P 500 官方鏡像獲取全美 NYSE + NASDAQ 普通股
    """
    headers = {"User-Agent": "Mozilla/5.0"}
    sp500_set = set()
    all_tickers = set()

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
                    if sym.isalpha() and 1 <= len(sym) <= 5:
                        all_tickers.add(sym)
        except Exception as e:
            print(f"[WARN] 官方股票列表讀取失敗 ({url}): {e}")

    print(f"[INFO] 原始全美普通股數量: {len(all_tickers)} 隻")
    return sorted(list(all_tickers)), sp500_set


def classify_minervini_pattern(close, high, low, vol, cur_close, sma50, high_52w, contraction_ratio, range_10d_pct, vdu_ratio, stop_dist_pct, rs_alpha):
    """
    幾何價格行為識別器：自動辨識 Minervini 經典形態並生成具體買入理據
    """
    # 1. High Tight Flag (HTF): 近 8 週 (40交易日) 曾急升 >= 85%，目前距 52週新高 <= 18% 且箱體緊湊
    low_40d = float(low.tail(40).min())
    surge_40d = (high_52w / low_40d - 1.0) if low_40d > 0 else 0.0
    dist_high_pct = (1.0 - cur_close / high_52w) * 100 if high_52w > 0 else 100.0

    if surge_40d >= 0.85 and dist_high_pct <= 18.0 and range_10d_pct <= 0.15:
        return (
            "High Tight Flag (HTF)",
            f"近 8 週急升 +{round(surge_40d * 100)}% 後於高位強勢橫盤（距新高僅 {round(dist_high_pct, 1)}%），屬罕見高爆發旗形。"
        )

    # 2. Cup-with-Handle (杯柄形態): 過去 35~130 日出現 12%~33% 圓底回調，近 10 日於上半部窄幅築柄且縮量
    if len(close) >= 130:
        base_high = float(high.tail(130).max())
        base_low = float(low.tail(130).min())
        cup_depth = (base_high - base_low) / base_high if base_high > 0 else 0.0
        # 確認過去 20 日內曾觸及杯沿高位附近（右杯沿成型），且目前處於杯身頂部 12% 內
        right_rim_high = float(high.tail(25).max())
        if 0.12 <= cup_depth <= 0.34 and right_rim_high >= base_high * 0.94 and dist_high_pct <= 12.0 and range_10d_pct <= 0.10 and vdu_ratio <= 0.88:
            return (
                "Cup-with-Handle (杯柄形態)",
                f"完成 {round(cup_depth * 100, 1)}% 深度圓底築底並回升至右杯沿，近 10 日形成緊湊手柄（振幅 {round(range_10d_pct * 100, 1)}%，量能萎縮 {vdu_ratio}x）。"
            )

    # 3. 3T / Classic VCP (波動率三重收縮): 波幅逐級收窄 + 成交量顯著乾涸 + 緊湊止蝕
    if contraction_ratio <= 0.68 and vdu_ratio <= 0.80 and stop_dist_pct <= 6.5:
        return (
            "Classic VCP (緊湊波動收縮)",
            f"波幅收縮至 50日均值 {contraction_ratio}x，成交量乾涸至 {vdu_ratio}x（沽壓枯竭），止蝕距離僅 {stop_dist_pct}% 具備極佳盈虧比。"
        )

    # 4. Low Cheat / 21EMA Pivot Shelf (均線貼靠買點): 股價緊貼上升 21EMA / 50SMA 之上窄幅整理
    ema21 = float(close.ewm(span=21, adjust=False).mean().iloc[-1])
    dist_ema21 = abs(cur_close - ema21) / ema21 * 100 if ema21 > 0 else 99
    if dist_ema21 <= 3.0 and range_10d_pct <= 0.09:
        return (
            "Low Cheat / 21EMA Shelf",
            f"股價緊貼上升 21EMA（偏離僅 {round(dist_ema21, 1)}%）築出窄幅平台，屬機構低風險偷步買點（止蝕 {stop_dist_pct}%）。"
        )

    # 5. RS Leader Power Breakout (強勢領頭羊突破)
    return (
        "RS Leader Trend Base",
        f"處於完整 Stage 2 主升浪，相對大市超額強度 RS Alpha +{round(rs_alpha, 1)}，距 52 週新高 {round(dist_high_pct, 1)}%。"
    )


def evaluate_technical_all_frameworks(df, spy_ret_3m, spy_ret_6m):
    """
    一次過計算 3 大框架所需全部技術指標：
    - Framework 1 (QTS-FACTOR 技術條件): Price > $1, Price > SMA50 & SMA200, 距 52W High <= 20%, AvgVol60D > 500K
    - Framework 2 (QTS-RS 技術條件): Price > SMA200, AvgVol10D > 500K, DollarVol > $50M, ADR% >= 4.0%, RS Alpha > 0
    - Framework 3 (Minervini VCP): 完整 Stage 2 均線多頭排列 + 波動收縮 (ATR10/50 <= 0.82) + 箱體 <= 16% + RS Alpha > 0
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
    if cur_close < 5.0:
        return None

    avg_vol_10 = float(vol.tail(10).mean())
    avg_vol_50 = float(vol.tail(50).mean())
    avg_vol_60 = float(vol.tail(60).mean())
    dollar_vol_50 = cur_close * avg_vol_50

    # 最基本全池流動性底線（避免死股）：50日均量 > 300K 或 成交額 > $15M
    if avg_vol_50 < 300_000 and dollar_vol_50 < 15_000_000:
        return None

    sma50 = float(close.rolling(50).mean().iloc[-1])
    sma150 = float(close.rolling(150).mean().iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1])
    sma200_20d_ago = float(close.rolling(200).mean().iloc[-21])

    high_52w = float(high.tail(252).max())
    low_52w = float(low.tail(252).min())
    pct_from_high = ((cur_close / high_52w) - 1.0) * 100 if high_52w > 0 else -100.0

    # 必須全部處於基本上升趨勢 (Price > SMA50 & SMA200)
    if not (cur_close > sma50 and cur_close > sma200):
        return None

    # 相對強度 RS Alpha (vs SPY)
    ret_3m = (cur_close / float(close.iloc[-63])) - 1.0 if len(close) >= 64 else 0.0
    ret_6m = (cur_close / float(close.iloc[-126])) - 1.0 if len(close) >= 127 else 0.0
    rs_alpha = ((ret_3m - spy_ret_3m) * 0.6 + (ret_6m - spy_ret_6m) * 0.4) * 100

    # ADR% (20日平均每日波幅百分比，對齊 TradingView QTS-(2) RS Leader)
    daily_range_pct = ((high - low) / close) * 100
    adr_pct = float(daily_range_pct.tail(20).mean())

    # ATR 收縮與成交量萎縮 (VDU)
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

    # --- 框架 1 (QTS-FACTOR 技術面) ---
    qts_factor_tech = (
        pct_from_high >= -20.0 and
        avg_vol_60 >= 500_000
    )

    # --- 框架 2 (QTS-RS Leader 技術面) ---
    qts_rs_pass = (
        avg_vol_10 >= 500_000 and
        dollar_vol_50 >= 50_000_000 and
        adr_pct >= 4.0 and
        rs_alpha > 0
    )

    # --- 框架 3 (Minervini Stage 2 + VCP 技術面) ---
    stage2_ok = (
        cur_close > sma150 and
        sma150 > sma200 and
        sma200 > sma200_20d_ago and
        sma50 > sma150 and
        sma50 > sma200 and
        cur_close >= low_52w * 1.30 and
        pct_from_high >= -25.0
    )
    minervini_vcp_pass = (
        stage2_ok and
        contraction_ratio <= 0.82 and
        range_10d_pct <= 0.16 and
        rs_alpha > 0
    )

    # 至少要通過其中 1 個技術框架先保留（節省財報抓取時間）
    if not (qts_factor_tech or qts_rs_pass or minervini_vcp_pass):
        return None

    pivot_price = round(float(high.tail(10).max()), 2)
    stop_loss = round(float(low.tail(10).min()) * 0.995, 2)
    stop_dist_pct = round(((pivot_price - stop_loss) / pivot_price) * 100, 2) if pivot_price > 0 else 0

    pattern_name, buy_reason = classify_minervini_pattern(
        close, high, low, vol, cur_close, sma50, high_52w,
        contraction_ratio, range_10d_pct, vdu_ratio, stop_dist_pct, rs_alpha
    )

    # VCP 技術評分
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
        "pctFromHigh": round(pct_from_high, 1),
        "adrPct": round(adr_pct, 2),
        "avgVolM": round(avg_vol_50 / 1e6, 2),
        "contractionRatio": round(contraction_ratio, 2),
        "vduRatio": round(vdu_ratio, 2),
        "rsAlpha": round(rs_alpha, 1),
        "vcpScore": min(100, score),
        "qtsFactorTech": bool(qts_factor_tech),
        "passQtsRs": bool(qts_rs_pass),
        "passMinerviniVcp": bool(minervini_vcp_pass),
        "patternName": pattern_name,
        "buyReason": buy_reason
    }


def fetch_fundamentals_and_earnings(ticker):
    """
    抓取市值、季度 & 年度 EPS / 營收增長、以及 14 日內業績風險
    """
    info_data = {
        "companyName": ticker,
        "sector": "Unknown",
        "marketCapB": None,
        "epsGrowthYoY": None,
        "revGrowthYoY": None,
        "annualEpsPositive": False,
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
            info_data["marketCapB"] = round(float(mc) / 1e9, 2)

        eg = inf.get("earningsQuarterlyGrowth")
        if eg is not None and not math.isnan(float(eg)):
            info_data["epsGrowthYoY"] = round(float(eg) * 100, 1)

        rg = inf.get("revenueGrowth")
        if rg is not None and not math.isnan(float(rg)):
            info_data["revGrowthYoY"] = round(float(rg) * 100, 1)

        trailing_eps = inf.get("trailingEps")
        forward_eps = inf.get("forwardEps")
        eg_yr = inf.get("earningsGrowth")
        if (eg_yr is not None and float(eg_yr) > 0) or (
            trailing_eps is not None and forward_eps is not None and float(forward_eps) > float(trailing_eps) > 0
        ):
            info_data["annualEpsPositive"] = True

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
    print("=== Triple-Framework US Screener (QTS-FACTOR + QTS-RS + Minervini VCP) ===")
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

                res = evaluate_technical_all_frameworks(sub_df, spy_ret_3m, spy_ret_6m)
                if res:
                    # 預先計算技術面命中框架數作排序優先級
                    tech_hits = int(res["qtsFactorTech"]) + int(res["passQtsRs"]) + int(res["passMinerviniVcp"])
                    candidates.append({
                        "ticker": sym,
                        "inSP500": sym in sp500_set,
                        "_techHits": tech_hits,
                        **res
                    })
            except Exception:
                continue
        time.sleep(0.5)

    print(f"有效日線股票: {liquid_scanned} 隻 | 初步通過至少 1 個框架: {len(candidates)} 隻")

    # 按命中框架數量、VCP 評分與 RS 強度排序，取前 110 隻抓基本面財報與市值
    candidates.sort(key=lambda x: (x["_techHits"], x["vcpScore"], x["rsAlpha"]), reverse=True)
    enriched = []

    for item in candidates[:110]:
        fund = fetch_fundamentals_and_earnings(item["ticker"])
        merged = {**item, **fund}
        merged.pop("_techHits", None)

        # 過濾掉市值低於 $300M (0.3B) 的微盤股
        if merged["marketCapB"] is not None and merged["marketCapB"] < 0.3:
            continue

        # 完整核對 Framework 1: QTS-FACTOR (技術面 + 市值>$300M + 季度EPS>0% + 季度營收>0%)
        eps_pos = (merged["epsGrowthYoY"] is not None and merged["epsGrowthYoY"] > 0)
        rev_pos = (merged["revGrowthYoY"] is not None and merged["revGrowthYoY"] > 0)
        mc_ok = (merged["marketCapB"] is None or merged["marketCapB"] >= 0.3)

        pass_qts_factor = bool(merged["qtsFactorTech"] and mc_ok and eps_pos and rev_pos)
        pass_qts_rs = bool(merged["passQtsRs"])
        pass_vcp = bool(merged["passMinerviniVcp"])

        frameworks = []
        if pass_qts_factor:
            frameworks.append("QTS-FACTOR")
        if pass_qts_rs:
            frameworks.append("QTS-RS")
        if pass_vcp:
            frameworks.append("VCP")

        # 若最終一個框架都未滿足（例如只有 qtsFactorTech 但 EPS 為負），則剔除
        if len(frameworks) == 0:
            continue

        merged["passQtsFactor"] = pass_qts_factor
        merged["passQtsRs"] = pass_qts_rs
        merged["passMinerviniVcp"] = pass_vcp
        merged["frameworks"] = frameworks
        merged["matchCount"] = len(frameworks)  # 3 = 全滿貫, 2 = 雙框架, 1 = 單框架

        # 綜合等級判定
        eps_strong = (merged["epsGrowthYoY"] is not None and merged["epsGrowthYoY"] >= 20)
        rev_strong = (merged["revGrowthYoY"] is not None and merged["revGrowthYoY"] >= 15)
        if len(frameworks) == 3 and merged["earningsSafe"]:
            merged["grade"] = "A+"
        elif len(frameworks) >= 2 and (eps_strong or rev_strong or merged["vcpScore"] >= 80):
            merged["grade"] = "A"
        else:
            merged["grade"] = "B"

        enriched.append(merged)
        time.sleep(0.18)

    # 最終排序：3/3 全滿貫優先 → 2/3 → 1/3 → VCP 評分 → RS Alpha
    enriched.sort(key=lambda x: (x["matchCount"], x["vcpScore"], x["rsAlpha"]), reverse=True)

    output = {
        "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "universeCount": liquid_scanned,
        "matchedCount": len(enriched),
        "candidates": enriched
    }

    with open("vcp_signals.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"完成！已輸出 {len(enriched)} 隻多框架候選股至 {os.path.abspath('vcp_signals.json')}")


if __name__ == "__main__":
    run_screener()
