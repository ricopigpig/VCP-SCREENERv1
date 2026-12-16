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


def analyze_macro_regime():
    """
    角色 ① 宏觀經濟師 (Macro Economist):
    掃描 SPY, QQQ, IWM 及 ^VIX，判定大市狀態並輸出 PM 建議總倉位上限
    """
    macro = {
        "regime": "CONFIRMED_UPTREND",
        "regimeLabel": "確認上升趨勢 (Confirmed Uptrend)",
        "recommendedExposurePct": 100,
        "recommendedSizing": "FP (1.0% 風險)",
        "vix": None,
        "spyAbove50": True,
        "spyAbove200": True,
        "qqqAbove50": True,
        "iwmAbove50": True,
        "macroScore": 85,
        "economistSummary": "美股主要指數穩守 50 日及 200 日均線之上，宏觀流動性配合，適合積極參與突破。",
        "pmPortfolioDirective": "大市處於健康上升週期，PM 建議可維持 70%–100% 總敞口，對 3/3 全滿貫 A+ 股採用 FP (1.0%) 標準倉位。"
    }
    try:
        idx_df = yf.download(["SPY", "QQQ", "IWM", "^VIX"], period="1y", interval="1d", group_by="ticker", progress=False, auto_adjust=True)

        def check_ma(sym):
            sub = idx_df[sym] if isinstance(idx_df.columns, pd.MultiIndex) else idx_df
            c = sub["Close"].dropna()
            cur = float(c.iloc[-1])
            s50 = float(c.rolling(50).mean().iloc[-1])
            s200 = float(c.rolling(200).mean().iloc[-1])
            return cur, cur > s50, cur > s200

        _, spy50, spy200 = check_ma("SPY")
        _, qqq50, qqq200 = check_ma("QQQ")
        _, iwm50, _ = check_ma("IWM")
        vix_val, _, _ = check_ma("^VIX")

        macro["vix"] = round(vix_val, 2)
        macro["spyAbove50"] = bool(spy50)
        macro["spyAbove200"] = bool(spy200)
        macro["qqqAbove50"] = bool(qqq50)
        macro["iwmAbove50"] = bool(iwm50)

        score = 50
        score += 15 if spy50 else -15
        score += 15 if spy200 else -20
        score += 10 if qqq50 else -10
        score += 10 if iwm50 else -5
        if vix_val < 18:
            score += 10
        elif vix_val > 25:
            score -= 20
        elif vix_val > 20:
            score -= 10
        score = max(10, min(100, score))
        macro["macroScore"] = score

        if not spy200 or vix_val >= 26 or (not spy50 and not qqq50 and not iwm50):
            macro["regime"] = "BEARISH_CORRECTION"
            macro["regimeLabel"] = "熊市調整 / 系統性逆風 (Bearish Correction)"
            macro["recommendedExposurePct"] = 20
            macro["recommendedSizing"] = "HP (0.5%) 或現金防守"
            macro["economistSummary"] = f"大市跌穿關鍵中期均線且 VIX 升至 {round(vix_val, 1)}，市場廣度轉弱，資金傾向避險。"
            macro["pmPortfolioDirective"] = "⚠️【PM 熊市防守指令】大市處於空頭調整期，請立即將組合總敞口壓縮至 20% 以下！新開倉一律縮減為 HP (0.5% 半倉)，弱勢持倉逢反彈減磅保留現金。"
        elif not spy50 or not qqq50 or vix_val >= 20:
            macro["regime"] = "CHOPPY_PRESSURE"
            macro["regimeLabel"] = "震盪承壓市況 (Uptrend Under Pressure)"
            macro["recommendedExposurePct"] = 50
            macro["recommendedSizing"] = "HP (0.5% 半倉試探)"
            macro["economistSummary"] = f"指數於 50 日線附近反覆拉鋸（VIX {round(vix_val, 1)}），板塊輪動加快，假突破風險上升。"
            macro["pmPortfolioDirective"] = "⚡【PM 震盪市控倉指令】大市承壓，建議將總敞口控制在 40%–50% 以內。僅限買入 3/3 全滿貫龍頭，並以 HP (0.5%) 分批試探，嚴禁追高。"
        else:
            macro["regime"] = "CONFIRMED_UPTREND"
            macro["regimeLabel"] = "確認上升趨勢 (Confirmed Uptrend)"
            macro["recommendedExposurePct"] = 100
            macro["recommendedSizing"] = "FP (1.0% 標準全倉)"
            macro["economistSummary"] = f"SPY、QQQ、IWM 同步企穩 50 日及 200 日均線之上，VIX 處於 {round(vix_val, 1)} 低波動區間，風險偏好健康。"
            macro["pmPortfolioDirective"] = "✅【PM 強勢進攻指令】宏觀與市場廣度全面配合，總敞口上限可開至 80%–100%。優先鎖定 3/3 全滿貫 A+ 股，按 FP (1.0%) 執行突破買入。"
    except Exception as e:
        print(f"[WARN] 宏觀指標讀取異常: {e}")

    return macro


def compute_rsi_and_macd(close):
    """
    計算常用技術指標：RSI(14) 與 MACD(12, 26, 9)
    """
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi14 = float((100 - (100 / (1 + rs))).iloc[-1])
    if math.isnan(rsi14):
        rsi14 = 50.0

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = float((macd_line - signal_line).iloc[-1])
    macd_bullish = bool(float(macd_line.iloc[-1]) > float(signal_line.iloc[-1]) and float(macd_line.iloc[-1]) > 0)

    return round(rsi14, 1), round(macd_hist, 3), macd_bullish


def evaluate_technical_all_frameworks(df, spy_ret_3m, spy_ret_6m):
    """
    計算 3 大框架 + 雙分析師 (Mark Minervini & William O'Neil) 技術幾何指標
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

    if avg_vol_50 < 300_000 and dollar_vol_50 < 15_000_000:
        return None

    sma20 = float(close.rolling(20).mean().iloc[-1])
    sma50 = float(close.rolling(50).mean().iloc[-1])
    sma150 = float(close.rolling(150).mean().iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1])
    sma200_20d_ago = float(close.rolling(200).mean().iloc[-21])
    ema21 = float(close.ewm(span=21, adjust=False).mean().iloc[-1])

    high_52w = float(high.tail(252).max())
    low_52w = float(low.tail(252).min())
    pct_from_high = ((cur_close / high_52w) - 1.0) * 100 if high_52w > 0 else -100.0

    if not (cur_close > sma50 and cur_close > sma200):
        return None

    ret_3m = (cur_close / float(close.iloc[-63])) - 1.0 if len(close) >= 64 else 0.0
    ret_6m = (cur_close / float(close.iloc[-126])) - 1.0 if len(close) >= 127 else 0.0
    rs_alpha = ((ret_3m - spy_ret_3m) * 0.6 + (ret_6m - spy_ret_6m) * 0.4) * 100

    daily_range_pct = ((high - low) / close) * 100
    adr_pct = float(daily_range_pct.tail(20).mean())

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

    # William O'Neil 機構吸納指標：近 50 日上漲日成交量 / 下跌日成交量 (Up/Down Volume Ratio)
    c_tail = close.tail(50)
    v_tail = vol.tail(50)
    diff_tail = c_tail.diff()
    up_vol = float(v_tail[diff_tail > 0].sum())
    down_vol = float(v_tail[diff_tail < 0].sum())
    ud_vol_ratio = round(up_vol / down_vol, 2) if down_vol > 0 else 1.5

    # RSI(14) & MACD
    rsi14, macd_hist, macd_bullish = compute_rsi_and_macd(close)

    # 3 大框架判斷
    qts_factor_tech = (pct_from_high >= -20.0 and avg_vol_60 >= 500_000)
    qts_rs_pass = (avg_vol_10 >= 500_000 and dollar_vol_50 >= 50_000_000 and adr_pct >= 4.0 and rs_alpha > 0)
    stage2_ok = (
        cur_close > sma150 and sma150 > sma200 and sma200 > sma200_20d_ago and
        sma50 > sma150 and sma50 > sma200 and cur_close >= low_52w * 1.30 and pct_from_high >= -25.0
    )
    minervini_vcp_pass = (stage2_ok and contraction_ratio <= 0.82 and range_10d_pct <= 0.16 and rs_alpha > 0)

    if not (qts_factor_tech or qts_rs_pass or minervini_vcp_pass):
        return None

    pivot_price = round(float(high.tail(10).max()), 2)
    stop_loss = round(float(low.tail(10).min()) * 0.995, 2)
    stop_dist_pct = round(((pivot_price - stop_loss) / pivot_price) * 100, 2) if pivot_price > 0 else 0

    # 幾何形態識別 (Minervini & O'Neil)
    low_40d = float(low.tail(40).min())
    surge_40d = (high_52w / low_40d - 1.0) if low_40d > 0 else 0.0
    dist_high_pct = abs(pct_from_high)
    dist_ema21 = abs(cur_close - ema21) / ema21 * 100 if ema21 > 0 else 99

    is_cwh = False
    cup_depth = 0.0
    if len(close) >= 130:
        base_high = float(high.tail(130).max())
        base_low = float(low.tail(130).min())
        cup_depth = (base_high - base_low) / base_high if base_high > 0 else 0.0
        right_rim_high = float(high.tail(25).max())
        if 0.12 <= cup_depth <= 0.34 and right_rim_high >= base_high * 0.94 and dist_high_pct <= 12.0 and range_10d_pct <= 0.11 and vdu_ratio <= 0.90:
            is_cwh = True

    if surge_40d >= 0.85 and dist_high_pct <= 18.0 and range_10d_pct <= 0.15:
        pattern_name = "High Tight Flag (HTF)"
        buy_reason = f"近 8 週急升 +{round(surge_40d * 100)}% 後於高位強勢橫盤（距新高 {round(dist_high_pct, 1)}%），屬罕見高爆發旗形。"
    elif is_cwh:
        pattern_name = "Cup-with-Handle (杯柄形態)"
        buy_reason = f"完成 {round(cup_depth * 100, 1)}% 圓底築底並回升至右杯沿，近 10 日形成緊湊手柄（振幅 {round(range_10d_pct * 100, 1)}%，量能萎縮 {vdu_ratio}x）。"
    elif contraction_ratio <= 0.68 and vdu_ratio <= 0.80 and stop_dist_pct <= 6.5:
        pattern_name = "Classic 3T VCP (三重收縮)"
        buy_reason = f"波幅收縮至 50日均值 {contraction_ratio}x，成交量乾涸至 {vdu_ratio}x，止蝕距離僅 {stop_dist_pct}% 具備極佳盈虧比。"
    elif dist_ema21 <= 3.0 and range_10d_pct <= 0.09:
        pattern_name = "Low Cheat / 21EMA Shelf"
        buy_reason = f"股價緊貼上升 21EMA（偏離 {round(dist_ema21, 1)}%）築出窄幅平台，屬機構低風險偷步買點。"
    else:
        pattern_name = "RS Leader Trend Base"
        buy_reason = f"處於 Stage 2 主升浪，相對大市超額強度 RS Alpha +{round(rs_alpha, 1)}，距 52 週新高 {round(dist_high_pct, 1)}%。"

    # --- 角色 ③ 股票分析師 A (Mark Minervini VCP & 技術指標專家) 評分 ---
    minervini_score = 45
    if stage2_ok:
        minervini_score += 20
    if contraction_ratio <= 0.65:
        minervini_score += 15
    elif contraction_ratio <= 0.82:
        minervini_score += 8
    if vdu_ratio <= 0.75:
        minervini_score += 10
    if 50 <= rsi14 <= 75 and macd_bullish:
        minervini_score += 10
    elif rsi14 > 80:
        minervini_score -= 5  # 短線超買提醒
    minervini_score = max(10, min(100, minervini_score))
    minervini_note = (
        f"Stage2={'通過' if stage2_ok else '部分'} | 收縮比 {contraction_ratio}x | 量比 {vdu_ratio}x | "
        f"RSI(14)={rsi14} ({'超買警戒' if rsi14 > 78 else '動能健康'}) | MACD={'金叉多頭' if macd_bullish else '整理中'}。"
    )

    # --- 角色 ④ 股票分析師 B (William O'Neil CANSLIM 專家) 評分 ---
    oneil_score = 45
    if dist_high_pct <= 10.0:
        oneil_score += 15
    elif dist_high_pct <= 20.0:
        oneil_score += 8
    if rs_alpha >= 15:
        oneil_score += 15
    elif rs_alpha > 0:
        oneil_score += 8
    if ud_vol_ratio >= 1.25:
        oneil_score += 15
    elif ud_vol_ratio >= 1.05:
        oneil_score += 8
    if is_cwh or surge_40d >= 0.85:
        oneil_score += 10
    oneil_score = max(10, min(100, oneil_score))
    oneil_note = (
        f"距52週新高 -{round(dist_high_pct, 1)}% | RS Alpha +{round(rs_alpha, 1)} | "
        f"陽量/陰量比 {ud_vol_ratio}x ({'機構明顯吸納' if ud_vol_ratio >= 1.2 else '供需平衡'}) | 形態：{pattern_name}。"
    )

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
        "udVolRatio": ud_vol_ratio,
        "rsi14": rsi14,
        "macdBullish": macd_bullish,
        "rsAlpha": round(rs_alpha, 1),
        "vcpScore": minervini_score,
        "qtsFactorTech": bool(qts_factor_tech),
        "passQtsRs": bool(qts_rs_pass),
        "passMinerviniVcp": bool(minervini_vcp_pass),
        "patternName": pattern_name,
        "buyReason": buy_reason,
        "minerviniScore": minervini_score,
        "minerviniNote": minervini_note,
        "oneilScore": oneil_score,
        "oneilNote": oneil_note
    }


def fetch_fundamentals_and_earnings(ticker):
    """
    角色 ② 會計師基本面審計數據 + 角色 ⑤ 風控業績日數據
    """
    info_data = {
        "companyName": ticker,
        "sector": "Unknown",
        "marketCapB": None,
        "epsGrowthYoY": None,
        "revGrowthYoY": None,
        "roePct": None,
        "debtToEquity": None,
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

        roe = inf.get("returnOnEquity")
        if roe is not None and not math.isnan(float(roe)):
            info_data["roePct"] = round(float(roe) * 100, 1)

        dte = inf.get("debtToEquity")
        if dte is not None and not math.isnan(float(dte)):
            info_data["debtToEquity"] = round(float(dte), 1)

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


def build_investment_committee_audit(merged, macro):
    """
    整合 6 人機構投研團隊審核報告：
    1. 宏觀經濟師 (Macro Economist)
    2. 註冊會計師 (Accountant)
    3. 股票分析師 A (Minervini VCP)
    4. 股票分析師 B (O'Neil CANSLIM)
    5. 風險管理總監 (CRO)
    6. 團隊主席兼組合經理 (Team Leader & PM Final Audit)
    """
    # ② 會計師審計 (Accountant)
    eps = merged["epsGrowthYoY"]
    rev = merged["revGrowthYoY"]
    roe = merged["roePct"]
    dte = merged["debtToEquity"]

    acc_score = 50
    if eps is not None:
        acc_score += 20 if eps >= 25 else (12 if eps > 0 else -15)
    if rev is not None:
        acc_score += 15 if rev >= 15 else (8 if rev > 0 else -10)
    if roe is not None and roe >= 15:
        acc_score += 10
    if dte is not None and dte > 200:
        acc_score -= 10
    acc_score = max(10, min(100, acc_score))

    eps_s = f"{eps:+.1f}%" if eps is not None else "N/A"
    rev_s = f"{rev:+.1f}%" if rev is not None else "N/A"
    roe_s = f"{roe:.1f}%" if roe is not None else "N/A"
    dte_s = f"{dte:.0f}%" if dte is not None else "N/A"
    accountant_note = f"季EPS {eps_s} | 季營收 {rev_s} | ROE {roe_s} | 負債率 {dte_s}（{'財報質素優良' if acc_score >= 70 else '基本面中性，需靠技術面嚴格止蝕'}）。"

    # ⑤ 風險管理總監 (CRO)
    stop_pct = merged["stopDistPct"]
    earn_safe = merged["earningsSafe"]
    days_earn = merged["daysToEarnings"]

    cro_score = 90
    risk_flags = []
    if not earn_safe:
        cro_score -= 45
        risk_flags.append(f"距離業績僅 {days_earn} 日（跳空風險紅線）")
    if stop_pct > 8.5:
        cro_score -= 25
        risk_flags.append(f"止蝕距離 {stop_pct}% 偏闊（超出 8% 上限）")
    elif stop_pct > 6.5:
        cro_score -= 10
        risk_flags.append(f"止蝕距離 {stop_pct}% 中等")
    if merged["adrPct"] > 8.5:
        cro_score -= 10
        risk_flags.append(f"日波幅 ADR {merged['adrPct']}% 極高，易震倉")
    cro_score = max(10, min(100, cro_score))

    cro_note = (
        f"止蝕距離 {stop_pct}% | {'✓ 業績安全窗' if earn_safe else f'⚠️ {days_earn}日內業績'} | "
        + ("風控完全通過。" if not risk_flags else "風控提示：" + "；".join(risk_flags) + "。")
    )

    # ⑥ 團隊主席兼 PM 最終裁決 (Team Leader & PM)
    composite_score = round(
        macro["macroScore"] * 0.15 +
        acc_score * 0.20 +
        merged["minerviniScore"] * 0.25 +
        merged["oneilScore"] * 0.20 +
        cro_score * 0.20
    )

    if not earn_safe or stop_pct > 10.0:
        pm_verdict = "VETO"
        pm_verdict_label = "🚫 VETO (風控否決)"
        pm_sizing = "0% (觀望)"
        pm_memo = f"【PM 最終否決】觸發風控紅線（{'臨近業績公佈' if not earn_safe else f'止蝕過闊 {stop_pct}%'}），嚴禁於業績前賭博開倉。"
    elif macro["regime"] == "BEARISH_CORRECTION":
        pm_verdict = "CONDITIONAL"
        pm_verdict_label = "⚠️ HP ONLY (熊市減倉試探)"
        pm_sizing = "HP 0.5% 風險 (嚴控總倉位 ≤20%)"
        pm_memo = f"【PM 熊市控倉裁決】個股技術與基本面達標（綜合 {composite_score} 分），但宏觀經濟師提示大市處於空頭調整，PM 指令僅限 HP (0.5%) 輕倉試探，切勿重倉。"
    elif merged["matchCount"] == 3 and composite_score >= 78 and macro["regime"] == "CONFIRMED_UPTREND":
        pm_verdict = "APPROVE"
        pm_verdict_label = "✅ APPROVE (批准 FP 全倉)"
        pm_sizing = "FP 1.0% 風險 (標準全倉)"
        pm_memo = f"【PM 最高級別批准】6 人團隊一致通過（綜合 {composite_score} 分），3/3 框架全滿貫 + 大市確認上升趨勢，批准於突破 Pivot ${merged['pivotPrice']} 時執行 FP (1.0%) 標準買入。"
    elif composite_score >= 68:
        pm_verdict = "CONDITIONAL"
        pm_verdict_label = "⚡ CONDITIONAL (建議 HP 半倉)"
        pm_sizing = "HP 0.5% 風險 (半倉起步)"
        pm_memo = f"【PM 審慎批准】綜合評分 {composite_score} 分，具備突破潛力，但受限於{'大市震盪承壓' if macro['regime'] != 'CONFIRMED_UPTREND' else '單一基本面/收縮指標未滿分'}，建議先以 HP (0.5%) 開倉，見利潤後再加碼。"
    else:
        pm_verdict = "VETO"
        pm_verdict_label = "⏸ WATCHLIST (繼續觀察)"
        pm_sizing = "0% (等待更緊湊收縮)"
        pm_memo = f"【PM 觀察指令】綜合評分 {composite_score} 分尚未達到機構級勝率門檻，建議放入觀察名單等待成交量進一步乾涸。"

    return {
        "committee": {
            "macroScore": macro["macroScore"],
            "macroNote": macro["economistSummary"],
            "accountantScore": acc_score,
            "accountantNote": accountant_note,
            "minerviniScore": merged["minerviniScore"],
            "minerviniNote": merged["minerviniNote"],
            "oneilScore": merged["oneilScore"],
            "oneilNote": oneil_note,
            "croScore": cro_score,
            "croNote": cro_note,
            "compositeScore": composite_score,
            "pmVerdict": pm_verdict,
            "pmVerdictLabel": pm_verdict_label,
            "pmSizing": pm_sizing,
            "pmMemo": pm_memo
        }
    }


def run_screener():
    print("=== 6-Agent AI Investment Committee & Triple-Framework US Screener ===")
    macro = analyze_macro_regime()
    print(f"[MACRO & PM] 大市狀態: {macro['regimeLabel']} | 建議總敞口上限: {macro['recommendedExposurePct']}%")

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

    candidates.sort(key=lambda x: (x["_techHits"], x["minerviniScore"], x["oneilScore"], x["rsAlpha"]), reverse=True)
    enriched = []

    for item in candidates[:110]:
        fund = fetch_fundamentals_and_earnings(item["ticker"])
        merged = {**item, **fund}
        merged.pop("_techHits", None)

        if merged["marketCapB"] is not None and merged["marketCapB"] < 0.3:
            continue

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

        if len(frameworks) == 0:
            continue

        merged["passQtsFactor"] = pass_qts_factor
        merged["passQtsRs"] = pass_qts_rs
        merged["passMinerviniVcp"] = pass_vcp
        merged["frameworks"] = frameworks
        merged["matchCount"] = len(frameworks)

        # 執行 6 人投研團隊最終審計
        audit_res = build_investment_committee_audit(merged, macro)
        merged.update(audit_res)

        enriched.append(merged)
        time.sleep(0.18)

    verdict_rank = {"APPROVE": 3, "CONDITIONAL": 2, "VETO": 1}
    enriched.sort(
        key=lambda x: (
            verdict_rank.get(x["committee"]["pmVerdict"], 0),
            x["matchCount"],
            x["committee"]["compositeScore"]
        ),
        reverse=True
    )

    output = {
        "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "macro": macro,
        "universeCount": liquid_scanned,
        "matchedCount": len(enriched),
        "candidates": enriched
    }

    with open("vcp_signals.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"完成！已輸出 {len(enriched)} 隻經 6 人投研團隊審核的候選股至 {os.path.abspath('vcp_signals.json')}")


if __name__ == "__main__":
    run_screener()
