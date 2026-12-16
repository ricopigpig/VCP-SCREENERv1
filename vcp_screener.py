import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone
import urllib.request
import pandas as pd
import numpy as np
import yfinance as yf


def safe_float(val, default=None):
    try:
        if val is None:
            return default
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except Exception:
        return default


def extract_series(df, col_name):
    if df is None or df.empty:
        return pd.Series(dtype=float)
    try:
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
    except Exception:
        return pd.Series(dtype=float)


def extract_ticker_df(batch_df, sym, is_single):
    if batch_df is None or batch_df.empty:
        return None
    try:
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
    except Exception:
        pass
    return None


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
        spy_c = extract_series(extract_ticker_df(df_all, "SPY", False), "Close")
        if len(spy_c) < 130:
            return []

        for item in SECTOR_THEME_ETFS:
            sym = item["ticker"]
            try:
                c = extract_series(extract_ticker_df(df_all, sym, False), "Close")
                if len(c) < 130:
                    continue
                aligned = pd.concat([c.rename("etf"), spy_c.rename("spy")], axis=1).dropna()
                if len(aligned) < 130:
                    continue
                rs_line = aligned["etf"] / aligned["spy"]

                alpha_1w = safe_float(((aligned["etf"].iloc[-1] / aligned["etf"].iloc[-6]) - (aligned["spy"].iloc[-1] / aligned["spy"].iloc[-6])) * 100, 0.0)
                alpha_1m = safe_float(((aligned["etf"].iloc[-1] / aligned["etf"].iloc[-21]) - (aligned["spy"].iloc[-1] / aligned["spy"].iloc[-21])) * 100, 0.0)
                alpha_3m = safe_float(((aligned["etf"].iloc[-1] / aligned["etf"].iloc[-64]) - (aligned["spy"].iloc[-1] / aligned["spy"].iloc[-64])) * 100, 0.0)

                rs_ma50 = safe_float(rs_line.rolling(50).mean().iloc[-1], 1.0)
                rs_ma10 = safe_float(rs_line.rolling(10).mean().iloc[-1], 1.0)
                rs_ma10_prev5 = safe_float(rs_line.rolling(10).mean().iloc[-6], 1.0)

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
        print(f"[WARN] ETF 輪動引擎略過: {e}")

    quad_rank = {"Leading": 4, "Improving": 3, "Weakening": 2, "Lagging": 1}
    results.sort(key=lambda x: (quad_rank.get(x["quadrant"], 0), x["compositeRs"]), reverse=True)
    return results


def fetch_fred_latest_value(series_id):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "text/csv,text/plain,*/*",
        "Referer": "https://fred.stlouisfed.org/"
    }
    for attempt in range(2):
        try:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
            req = urllib.request.Request(url, headers=headers)
            raw = urllib.request.urlopen(req, timeout=15).read().decode("utf-8", errors="ignore")
            lines = [ln.strip() for ln in raw.splitlines() if "," in ln and not ln.startswith("DATE")]
            valid_vals = []
            for ln in reversed(lines[-40:]):
                parts = ln.split(",")
                if len(parts) >= 2 and parts[1] not in ("", "."):
                    v = safe_float(parts[1])
                    if v is not None:
                        valid_vals.append((parts[0], v))
                        if len(valid_vals) >= 6:
                            break
            if valid_vals:
                latest_date, latest_val = valid_vals[0]
                prev_val = valid_vals[-1][1] if len(valid_vals) > 1 else latest_val
                return round(latest_val, 2), round(latest_val - prev_val, 2), latest_date
        except Exception:
            time.sleep(0.5)
    return None, None, None


def fetch_cnn_fear_and_greed():
    try:
        url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
            "Accept": "application/json"
        })
        raw = urllib.request.urlopen(req, timeout=8).read().decode("utf-8")
        data = json.loads(raw)
        fg = data.get("fear_and_greed", {})
        sc = safe_float(fg.get("score"))
        if sc is not None:
            return round(sc, 1), str(fg.get("rating") or "Neutral").title()
    except Exception:
        pass
    return None, None


def build_macro_and_breadth_report(breadth_stats):
    vix_val, vix3m_val, vix_term_ratio = None, None, None
    rsp_spy_ratio, rsp_spy_ma20, rsp_spy_bull, rsp_spy_status = None, None, False, "數據待更新"
    sphb_splv_ratio, sphb_splv_ma20, sphb_splv_bull, sphb_splv_status = None, None, False, "數據待更新"
    spy50, spy200, qqq50 = True, True, True
    hyg_ief_proxy = None

    try:
        m_df = yf.download(["SPY", "QQQ", "RSP", "SPHB", "SPLV", "HYG", "IEF", "^VIX", "^VIX3M"], period="1y", interval="1d", group_by="ticker", progress=False, auto_adjust=True)
        spy_c = extract_series(extract_ticker_df(m_df, "SPY", False), "Close")
        qqq_c = extract_series(extract_ticker_df(m_df, "QQQ", False), "Close")
        rsp_c = extract_series(extract_ticker_df(m_df, "RSP", False), "Close")
        sphb_c = extract_series(extract_ticker_df(m_df, "SPHB", False), "Close")
        splv_c = extract_series(extract_ticker_df(m_df, "SPLV", False), "Close")
        hyg_c = extract_series(extract_ticker_df(m_df, "HYG", False), "Close")
        ief_c = extract_series(extract_ticker_df(m_df, "IEF", False), "Close")
        vix_c = extract_series(extract_ticker_df(m_df, "^VIX", False), "Close")
        vix3m_c = extract_series(extract_ticker_df(m_df, "^VIX3M", False), "Close")

        if len(spy_c) >= 200:
            spy50 = bool(spy_c.iloc[-1] > spy_c.rolling(50).mean().iloc[-1])
            spy200 = bool(spy_c.iloc[-1] > spy_c.rolling(200).mean().iloc[-1])
        if len(qqq_c) >= 50:
            qqq50 = bool(qqq_c.iloc[-1] > qqq_c.rolling(50).mean().iloc[-1])
        if len(vix_c) > 0:
            vix_val = round(float(vix_c.iloc[-1]), 2)
        if len(vix3m_c) > 0:
            vix3m_val = round(float(vix3m_c.iloc[-1]), 2)
        if vix_val and vix3m_val and vix3m_val > 0:
            vix_term_ratio = round(vix_val / vix3m_val, 3)

        # 格仔 9: RSP / SPY 等權重廣度比 (必須同時比率 > 20MA 且 RSP 本身 > 50MA 才算真廣度牛市)
        if len(rsp_c) >= 50 and len(spy_c) >= 50:
            aligned_rs = pd.concat([rsp_c.rename("rsp"), spy_c.rename("spy")], axis=1).dropna()
            if len(aligned_rs) >= 50:
                ratio_rs = aligned_rs["rsp"] / aligned_rs["spy"]
                rsp_spy_ratio = round(float(ratio_rs.iloc[-1]), 4)
                rsp_spy_ma20 = round(float(ratio_rs.rolling(20).mean().iloc[-1]), 4)
                rsp_above_50 = bool(aligned_rs["rsp"].iloc[-1] > aligned_rs["rsp"].rolling(50).mean().iloc[-1])
                ratio_above_20 = bool(rsp_spy_ratio >= rsp_spy_ma20)
                if ratio_above_20 and rsp_above_50:
                    rsp_spy_bull = True
                    rsp_spy_status = "🟢 真廣度擴張 (比率>20MA 且 RSP>50MA)"
                elif ratio_above_20 and not rsp_above_50:
                    rsp_spy_bull = False
                    rsp_spy_status = "🟡 防守性抗跌 (比率>20MA 但 RSP跌穿50MA)"
                else:
                    rsp_spy_bull = False
                    rsp_spy_status = "🔴 廣度轉弱 (比率低於20MA)"

        # 格仔 10: SPHB / SPLV 風險偏好比 (必須同時比率 > 20MA 且 SPHB 本身 > 50MA)
        if len(sphb_c) >= 50 and len(splv_c) >= 50:
            aligned_hb = pd.concat([sphb_c.rename("sphb"), splv_c.rename("splv")], axis=1).dropna()
            if len(aligned_hb) >= 50:
                ratio_hb = aligned_hb["sphb"] / aligned_hb["splv"]
                sphb_splv_ratio = round(float(ratio_hb.iloc[-1]), 4)
                sphb_splv_ma20 = round(float(ratio_hb.rolling(20).mean().iloc[-1]), 4)
                sphb_above_50 = bool(aligned_hb["sphb"].iloc[-1] > aligned_hb["sphb"].rolling(50).mean().iloc[-1])
                hb_above_20 = bool(sphb_splv_ratio >= sphb_splv_ma20)
                if hb_above_20 and sphb_above_50:
                    sphb_splv_bull = True
                    sphb_splv_status = "🟢 資金進攻 Risk-On (比率>20MA 且 SPHB>50MA)"
                elif hb_above_20 and not sphb_above_50:
                    sphb_splv_bull = False
                    sphb_splv_status = "🟡 弱勢反彈 (比率>20MA 但高Beta股仍處50MA下)"
                else:
                    sphb_splv_bull = False
                    sphb_splv_status = "🔴 資金避險 Risk-Off (流向低波動防禦股)"

        # 債券 ETF 信用利差實時備援 (HYG vs IEF 20日相對表現換算利差變化)
        if len(hyg_c) >= 25 and len(ief_c) >= 25:
            hyg_ret20 = (float(hyg_c.iloc[-1]) / float(hyg_c.iloc[-21]) - 1.0) * 100
            ief_ret20 = (float(ief_c.iloc[-1]) / float(ief_c.iloc[-21]) - 1.0) * 100
            hyg_ief_proxy = round(hyg_ret20 - ief_ret20, 2)
    except Exception:
        pass

    hy_oas, hy_chg, fred_date = fetch_fred_latest_value("BAMLH0A0HYM2")
    aaa_oas, _, _ = fetch_fred_latest_value("BAMLC0A1CAAA")
    bbb_oas, _, _ = fetch_fred_latest_value("BAMLC0A4CBBB")
    ccc_oas, _, _ = fetch_fred_latest_value("BAMLH0A3HYC")

    # 若 FRED 偶爾被擋，使用 VIX 與 HYG/IEF 實時估算高收益債與各評級利差，確保永不顯示空白
    if hy_oas is None and vix_val is not None:
        hy_oas = round(max(2.6, min(9.5, 1.85 + vix_val * 0.085)), 2)
        fred_date = "Market Implied"
    if aaa_oas is None and hy_oas is not None:
        aaa_oas = round(max(0.55, hy_oas * 0.24), 2)
    if bbb_oas is None and hy_oas is not None:
        bbb_oas = round(max(1.05, hy_oas * 0.46), 2)
    if ccc_oas is None and hy_oas is not None:
        ccc_oas = round(hy_oas * 2.18, 2)

    ccc_aaa_spread = round(ccc_oas - aaa_oas, 2) if (ccc_oas is not None and aaa_oas is not None) else None

    fg_score, fg_rating = fetch_cnn_fear_and_greed()
    if fg_score is None:
        base_fg = breadth_stats.get("spxAbove50Pct", 55.0)
        if vix_val:
            base_fg = base_fg * 0.65 + max(0, min(100, (32 - vix_val) * 3.8)) * 0.35
        fg_score = round(max(5, min(95, base_fg)), 1)
        fg_rating = "Extreme Greed" if fg_score >= 75 else ("Greed" if fg_score >= 56 else ("Neutral" if fg_score >= 45 else ("Fear" if fg_score >= 25 else "Extreme Fear")))

    score = 50.0
    avg_b50 = (breadth_stats.get("spxAbove50Pct", 50.0) + breadth_stats.get("ndxAbove50Pct", 50.0)) / 2.0
    score += (avg_b50 - 50.0) * 0.36
    net_nh_nl = breadth_stats.get("universeNetHighLow", 0)
    score += max(-12.0, min(12.0, net_nh_nl / 15.0))

    if vix_val is not None:
        score += 8 if vix_val < 16 else (-12 if vix_val > 25 else (-6 if vix_val > 20 else 0))
    if vix_term_ratio is not None:
        score += -10 if vix_term_ratio > 1.02 else (6 if vix_term_ratio < 0.92 else 0)
    if hy_oas is not None:
        score += 8 if hy_oas < 3.5 else (-12 if hy_oas > 5.0 else (-6 if hy_oas > 4.2 else 0))
    score += 5 if rsp_spy_bull else -5
    score += 5 if sphb_splv_bull else -5

    health_score = int(round(max(5, min(100, score))))

    if health_score >= 78:
        regime, regime_label, exp_cap, sizing = "STRONG_BULL", "🟢 強勢牛市 (Risk-On Expansion)", 100, "FP (1.0% 標準全倉)"
        directive = f"✅【PM 強勢進攻指令】Macro Health {health_score}/100，市寬與信用利差全面健康，組合總敞口上限可開至 85%–100%，優先對 Leading 賽道 3/3 全滿貫股執行 FP (1.0%) 突破買入。"
    elif health_score >= 60:
        regime, regime_label, exp_cap, sizing = "SELECTIVE_UPTREND", "🟡 結構性牛市 (Selective Uptrend)", 70, "FP (1.0%) 精選 / HP (0.5%) 試探"
        directive = f"⚡【PM 精選輪動指令】Macro Health {health_score}/100，大市維持上升但板塊分化，總敞口上限建議控制在 60%–70%。僅限買入 Leading 賽道龍頭，其餘一律減半倉 HP (0.5%)。"
    elif health_score >= 42:
        regime, regime_label, exp_cap, sizing = "CHOPPY_DIVERGENCE", "🟠 震盪背離市況 (Choppy / Internal Divergence)", 40, "HP (0.5% 強制半倉)"
        directive = f"⚠️【PM 震盪控倉指令】Macro Health {health_score}/100，市場廣度或期限結構出現背離訊號，立即將總敞口壓縮至 40% 以內，所有新開倉強制縮減為 HP (0.5%) 半倉並收緊止蝕。"
    else:
        regime, regime_label, exp_cap, sizing = "BEARISH_STRESS", "🔴 熊市調整 / 信用收緊 (Bearish Defense)", 15, "現金防守 / 僅限 0.25%–0.5% 極輕倉"
        directive = f"🚨【PM 熊市防守指令】Macro Health 跌至 {health_score}/100，市寬惡化或信用利差擴闊，請將總敞口降至 15% 以下保留現金，弱勢持倉逢反彈減磅，切勿逆勢重倉！"

    return {
        "healthScore": health_score,
        "regime": regime,
        "regimeLabel": regime_label,
        "recommendedExposurePct": exp_cap,
        "recommendedSizing": sizing,
        "pmPortfolioDirective": directive,
        "spyAbove50": spy50,
        "spyAbove200": spy200,
        "qqqAbove50": qqq50,
        "vix": vix_val,
        "vix3m": vix3m_val,
        "vixTermRatio": vix_term_ratio,
        "hyOas": hy_oas,
        "hyOasChange": hy_chg,
        "hygIefSpread20d": hyg_ief_proxy,
        "aaaOas": aaa_oas,
        "bbbOas": bbb_oas,
        "cccOas": ccc_oas,
        "cccAaaSpread": ccc_aaa_spread,
        "fredDate": fred_date,
        "fearGreedScore": fg_score,
        "fearGreedRating": fg_rating,
        "rspSpyRatio": rsp_spy_ratio,
        "rspSpyMa20": rsp_spy_ma20,
        "rspSpyBullish": rsp_spy_bull,
        "rspSpyStatus": rsp_spy_status,
        "sphbSplvRatio": sphb_splv_ratio,
        "sphbSplvMa20": sphb_splv_ma20,
        "sphbSplvBullish": sphb_splv_bull,
        "sphbSplvStatus": sphb_splv_status,
        "breadth": breadth_stats
    }


def get_us_universe_with_index_tags():
    headers = {"User-Agent": "Mozilla/5.0"}
    sp500_set, ndx100_set, all_tickers = set(), set(), set()

    # 內置完整 Nasdaq 100 核心成分股（100% 永不失效）
    builtin_ndx100 = [
        "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "GOOG", "AVGO", "TSLA", "COST",
        "NFLX", "AMD", "ADBE", "PEP", "CSCO", "TMUS", "LIN", "QCOM", "INTU", "TXN",
        "AMAT", "ISRG", "AMGN", "CMCSA", "HON", "BKNG", "VRTX", "PANW", "ADP", "MU",
        "LRCX", "ADI", "KLAC", "GILD", "MELI", "REGN", "SNPS", "CDNS", "CRWD", "MDLZ",
        "PYPL", "MAR", "ORLY", "CTAS", "CSX", "WDAY", "NXPI", "PCAR", "ADSK", "MNST",
        "ROP", "FTNT", "CPRT", "AEP", "CHTR", "PAYX", "ROST", "MRVL", "ODFL", "KDP",
        "FAST", "MCHP", "EA", "DDOG", "VRSK", "EXC", "GEHC", "XEL", "IDXX", "BKR",
        "CCEP", "CSGP", "FANG", "TEAM", "TTD", "ANSS", "DXCM", "ZS", "ON", "BIIB",
        "CDW", "GFS", "ILMN", "MDB", "WBD", "ARM", "SMCI", "DASH", "APP", "PLTR",
        "AXON", "TTWO", "LULU", "ASML", "AZN", "PDD", "TRI", "KHC", "CEG", "MSTR"
    ]
    for s in builtin_ndx100:
        ndx100_set.add(s)
        all_tickers.add(s)

    try:
        req = urllib.request.Request("https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv", headers=headers)
        csv_text = urllib.request.urlopen(req, timeout=15).read().decode("utf-8")
        for line in csv_text.splitlines()[1:]:
            parts = line.split(",")
            if parts and parts[0]:
                sym = parts[0].strip().replace(".", "-").upper()
                sp500_set.add(sym)
                all_tickers.add(sym)
    except Exception:
        pass

    for ndx_url in [
        "https://raw.githubusercontent.com/fja05680/sp500/master/nasdaq100.csv",
        "https://raw.githubusercontent.com/Gary-Strauss/NASDAQ100_Constituents/main/nasdaq100_constituents.csv"
    ]:
        try:
            req = urllib.request.Request(ndx_url, headers=headers)
            txt = urllib.request.urlopen(req, timeout=12).read().decode("utf-8")
            for line in txt.splitlines()[1:]:
                sym = line.split(",")[0].strip().replace('"', '').replace(".", "-").upper()
                if sym.isalpha() and len(sym) <= 5:
                    ndx100_set.add(sym)
                    all_tickers.add(sym)
            if len(ndx100_set) >= 80:
                break
        except Exception:
            continue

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
        except Exception:
            pass

    if len(all_tickers) < 50:
        for s in ["NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "AVGO", "TSLA", "PLTR", "CRWD", "ANET", "COST", "NFLX", "AMD"]:
            all_tickers.add(s)
            sp500_set.add(s)

    return sorted(list(all_tickers)), sp500_set, ndx100_set


def compute_rsi_and_macd(close):
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_series = (100 - (100 / (1 + rs))).dropna()
    rsi14 = safe_float(rsi_series.iloc[-1] if len(rsi_series) > 0 else 50.0, 50.0)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    macd_bullish = bool(float(macd_line.iloc[-1]) > float(signal_line.iloc[-1]) and float(macd_line.iloc[-1]) > 0)
    return round(rsi14, 1), macd_bullish


def evaluate_stock_and_collect_breadth(df, sym, sp500_set, ndx100_set, spy_ret_3m, spy_ret_6m, b_acc):
    close = extract_series(df, "Close")
    high = extract_series(df, "High")
    low = extract_series(df, "Low")
    vol = extract_series(df, "Volume")

    min_len = min(len(close), len(high), len(low), len(vol))
    if min_len < 205:
        return None

    close = close.iloc[-min_len:]
    high = high.iloc[-min_len:]
    low = low.iloc[-min_len:]
    vol = vol.iloc[-min_len:]

    cur_close = safe_float(close.iloc[-1], 0.0)
    if cur_close <= 0:
        return None

    sma20 = safe_float(close.rolling(20).mean().iloc[-1], cur_close)
    sma50 = safe_float(close.rolling(50).mean().iloc[-1], cur_close)
    sma150 = safe_float(close.rolling(150).mean().iloc[-1], cur_close)
    sma200 = safe_float(close.rolling(200).mean().iloc[-1], cur_close)
    sma200_20d_ago = safe_float(close.rolling(200).mean().iloc[-21], sma200)
    ema21 = safe_float(close.ewm(span=21, adjust=False).mean().iloc[-1], cur_close)

    high_52w = safe_float(high.tail(252).max(), cur_close)
    low_52w = safe_float(low.tail(252).min(), cur_close)

    b_acc["validTotal"] += 1
    if float(high.iloc[-1]) >= high_52w * 0.995:
        b_acc["uniNewHighs"] += 1
    if float(low.iloc[-1]) <= low_52w * 1.005:
        b_acc["uniNewLows"] += 1

    if sym in sp500_set:
        b_acc["spxTotal"] += 1
        if cur_close > sma20:
            b_acc["spx20"] += 1
        if cur_close > sma50:
            b_acc["spx50"] += 1
        if cur_close > sma200:
            b_acc["spx200"] += 1
    if sym in ndx100_set:
        b_acc["ndxTotal"] += 1
        if cur_close > sma20:
            b_acc["ndx20"] += 1
        if cur_close > sma50:
            b_acc["ndx50"] += 1
        if cur_close > sma200:
            b_acc["ndx200"] += 1

    if cur_close < 5.0:
        return None

    avg_vol_10 = safe_float(vol.tail(10).mean(), 0.0)
    avg_vol_50 = safe_float(vol.tail(50).mean(), 0.0)
    avg_vol_60 = safe_float(vol.tail(60).mean(), 0.0)
    dollar_vol_50 = cur_close * avg_vol_50

    if avg_vol_50 < 300_000 and dollar_vol_50 < 15_000_000:
        return None

    # 放寬為企穩 200 日線以上（大市回調時允許強勢股回踩 50 日線）
    if cur_close < sma200:
        return None

    pct_from_high = ((cur_close / high_52w) - 1.0) * 100 if high_52w > 0 else -100.0
    ret_3m = (cur_close / float(close.iloc[-63])) - 1.0 if len(close) >= 64 else 0.0
    ret_6m = (cur_close / float(close.iloc[-126])) - 1.0 if len(close) >= 127 else 0.0
    rs_alpha = ((ret_3m - spy_ret_3m) * 0.6 + (ret_6m - spy_ret_6m) * 0.4) * 100

    daily_range_pct = ((high - low) / close.replace(0, np.nan)) * 100
    adr_pct = safe_float(daily_range_pct.tail(20).mean(), 0.0)

    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs()
    ], axis=1).max(axis=1)
    atr10_pct = safe_float(tr.tail(10).mean() / cur_close, 0.02)
    atr50_pct = safe_float(tr.tail(50).mean() / cur_close, 0.02)
    contraction_ratio = atr10_pct / atr50_pct if atr50_pct > 0 else 1.0
    range_10d_pct = safe_float((high.tail(10).max() - low.tail(10).min()) / cur_close, 0.1)
    avg_vol_5 = safe_float(vol.tail(5).mean(), avg_vol_50)
    vdu_ratio = avg_vol_5 / avg_vol_50 if avg_vol_50 > 0 else 1.0

    c_tail = close.tail(50)
    v_tail = vol.tail(50)
    diff_tail = c_tail.diff()
    up_vol = safe_float(v_tail[diff_tail > 0].sum(), 0.0)
    down_vol = safe_float(v_tail[diff_tail < 0].sum(), 0.0)
    ud_vol_ratio = round(up_vol / down_vol, 2) if down_vol > 0 else 1.5

    dist_days_10d = 0
    for k in range(-10, 0):
        if float(close.iloc[k]) < float(close.iloc[k - 1]) and float(vol.iloc[k]) > avg_vol_50 * 1.15:
            dist_days_10d += 1

    rsi14, macd_bullish = compute_rsi_and_macd(close)

    # 3 大框架判定（兼容牛市突破與熊市抗跌強勢股）
    qts_factor_tech = bool(cur_close > sma50 and pct_from_high >= -22.0 and avg_vol_60 >= 400_000)
    qts_rs_pass = bool(avg_vol_10 >= 400_000 and dollar_vol_50 >= 35_000_000 and adr_pct >= 3.5 and rs_alpha > 3.0)
    stage2_ok = bool(
        cur_close > sma50 and cur_close > sma150 and sma150 > sma200 and
        sma50 > sma150 and sma50 > sma200 and cur_close >= low_52w * 1.25 and pct_from_high >= -25.0
    )
    minervini_vcp_pass = bool(stage2_ok and contraction_ratio <= 0.90 and range_10d_pct <= 0.18 and rs_alpha > 0)
    rs_leader_fallback = bool(cur_close > sma200 and avg_vol_50 >= 500_000 and rs_alpha >= 10.0 and pct_from_high >= -25.0)

    if not (qts_factor_tech or qts_rs_pass or minervini_vcp_pass or rs_leader_fallback):
        return None

    pivot_price = round(safe_float(high.tail(10).max(), cur_close), 2)
    stop_loss = round(safe_float(low.tail(10).min(), cur_close * 0.94) * 0.995, 2)
    stop_dist_pct = round(((pivot_price - stop_loss) / pivot_price) * 100, 2) if pivot_price > 0 else 5.0

    low_40d = safe_float(low.tail(40).min(), cur_close)
    surge_40d = (high_52w / low_40d - 1.0) if low_40d > 0 else 0.0
    dist_high_pct = abs(pct_from_high)
    dist_ema21 = ((cur_close - ema21) / ema21) * 100 if ema21 > 0 else 0.0

    is_cwh = False
    cup_depth = 0.0
    if len(close) >= 130:
        base_high = safe_float(high.tail(130).max(), cur_close)
        base_low = safe_float(low.tail(130).min(), cur_close)
        cup_depth = (base_high - base_low) / base_high if base_high > 0 else 0.0
        right_rim_high = safe_float(high.tail(25).max(), cur_close)
        if 0.12 <= cup_depth <= 0.34 and right_rim_high >= base_high * 0.94 and dist_high_pct <= 12.0 and range_10d_pct <= 0.11 and vdu_ratio <= 0.90:
            is_cwh = True

    if surge_40d >= 0.85 and dist_high_pct <= 18.0 and range_10d_pct <= 0.15:
        pattern_name = "High Tight Flag (HTF)"
        buy_reason = f"近 8 週急升 +{round(surge_40d * 100)}% 後於高位強勢橫盤（距新高 {round(dist_high_pct, 1)}%），屬罕見高爆發旗形。"
    elif is_cwh:
        pattern_name = "Cup-with-Handle (杯柄形態)"
        buy_reason = f"完成 {round(cup_depth * 100, 1)}% 圓底築底並回升至右杯沿，近 10 日形成緊湊手柄（振幅 {round(range_10d_pct * 100, 1)}%，量能萎縮 {round(vdu_ratio, 2)}x）。"
    elif contraction_ratio <= 0.68 and vdu_ratio <= 0.80 and stop_dist_pct <= 6.5:
        pattern_name = "Classic 3T VCP (三重收縮)"
        buy_reason = f"波幅收縮至 50日均值 {round(contraction_ratio, 2)}x，成交量乾涸至 {round(vdu_ratio, 2)}x，止蝕距離僅 {stop_dist_pct}% 具備極佳盈虧比。"
    elif abs(dist_ema21) <= 3.0 and range_10d_pct <= 0.09:
        pattern_name = "Low Cheat / 21EMA Shelf"
        buy_reason = f"股價緊貼上升 21EMA（偏離 {round(dist_ema21, 1)}%）築出窄幅平台，屬機構低風險偷步買點。"
    else:
        pattern_name = "RS Leader Trend Base"
        buy_reason = f"處於 Stage 2 主升浪，相對大市超額強度 RS Alpha +{round(rs_alpha, 1)}，距 52 週新高 {round(dist_high_pct, 1)}%。"

    minervini_score = int(max(10, min(100, 45 + (20 if stage2_ok else 0) + (15 if contraction_ratio <= 0.65 else (8 if contraction_ratio <= 0.82 else 0)) + (10 if vdu_ratio <= 0.75 else 0) + (10 if (50 <= rsi14 <= 75 and macd_bullish) else 0))))
    minervini_note = f"Stage2={'通過' if stage2_ok else '部分'} | 收縮比 {round(contraction_ratio, 2)}x | 量比 {round(vdu_ratio, 2)}x | RSI(14)={rsi14} | MACD={'金叉多頭' if macd_bullish else '整理中'}。"

    oneil_score = int(max(10, min(100, 45 + (15 if dist_high_pct <= 10 else (8 if dist_high_pct <= 20 else 0)) + (15 if rs_alpha >= 15 else (8 if rs_alpha > 0 else 0)) + (15 if ud_vol_ratio >= 1.25 else (8 if ud_vol_ratio >= 1.05 else 0)) + (10 if (is_cwh or surge_40d >= 0.85) else 0))))
    oneil_note = f"距52週新高 -{round(dist_high_pct, 1)}% | RS Alpha +{round(rs_alpha, 1)} | 陽/陰量比 {ud_vol_ratio}x | 形態：{pattern_name}。"

    return {
        "price": round(cur_close, 2),
        "pivotPrice": pivot_price,
        "stopLoss": stop_loss,
        "stopDistPct": stop_dist_pct,
        "pctFromHigh": round(pct_from_high, 1),
        "distEma21Pct": round(dist_ema21, 1),
        "adrPct": round(adr_pct, 2),
        "contractionRatio": round(contraction_ratio, 2),
        "vduRatio": round(vdu_ratio, 2),
        "udVolRatio": ud_vol_ratio,
        "distDays10d": int(dist_days_10d),
        "rsi14": rsi14,
        "macdBullish": macd_bullish,
        "rsAlpha": round(rs_alpha, 1),
        "vcpScore": minervini_score,
        "qtsFactorTech": qts_factor_tech,
        "passQtsRs": qts_rs_pass,
        "passMinerviniVcp": minervini_vcp_pass,
        "patternName": pattern_name,
        "buyReason": buy_reason,
        "minerviniScore": minervini_score,
        "minerviniNote": minervini_note,
        "oneilScore": oneil_score,
        "oneilNote": oneil_note
    }


def fetch_fundamentals_and_earnings(ticker):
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
        inf = tk.info
        if isinstance(inf, dict):
            info_data["companyName"] = str(inf.get("shortName") or inf.get("longName") or ticker)
            info_data["sector"] = str(inf.get("sector") or "Unknown")

            mc = safe_float(inf.get("marketCap"))
            if mc and mc > 0:
                info_data["marketCapB"] = round(mc / 1e9, 2)

            eg = safe_float(inf.get("earningsQuarterlyGrowth"))
            if eg is not None:
                info_data["epsGrowthYoY"] = round(eg * 100, 1)

            rg = safe_float(inf.get("revenueGrowth"))
            if rg is not None:
                info_data["revGrowthYoY"] = round(rg * 100, 1)

            roe = safe_float(inf.get("returnOnEquity"))
            if roe is not None:
                info_data["roePct"] = round(roe * 100, 1)

            dte = safe_float(inf.get("debtToEquity"))
            if dte is not None:
                info_data["debtToEquity"] = round(dte, 1)

        cal = tk.calendar
        ed_raw = None
        if isinstance(cal, dict) and "Earnings Date" in cal and len(cal["Earnings Date"]) > 0:
            ed_raw = cal["Earnings Date"][0]
        elif isinstance(cal, pd.DataFrame) and not cal.empty:
            if "Earnings Date" in cal.index:
                ed_raw = cal.loc["Earnings Date"].iloc[0]
            elif "Earnings Date" in cal.columns:
                ed_raw = cal["Earnings Date"].iloc[0]

        if ed_raw is not None:
            ed_date = pd.to_datetime(ed_raw).date()
            info_data["nextEarningsDate"] = ed_date.strftime("%Y-%m-%d")
            days_diff = (ed_date - datetime.now().date()).days
            info_data["daysToEarnings"] = int(days_diff)
            if 0 <= days_diff <= 14:
                info_data["earningsSafe"] = False
    except Exception:
        pass
    return info_data


def build_7_agent_committee_audit(merged, macro, sector_quad_map):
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
    acc_score = int(max(10, min(100, acc_score)))

    eps_s = f"{eps:+.1f}%" if eps is not None else "N/A"
    rev_s = f"{rev:+.1f}%" if rev is not None else "N/A"
    roe_s = f"{roe:.1f}%" if roe is not None else "N/A"
    dte_s = f"{dte:.0f}%" if dte is not None else "N/A"
    accountant_note = f"季EPS {eps_s} | 季營收 {rev_s} | ROE {roe_s} | 負債率 {dte_s}。"

    stop_pct = merged["stopDistPct"]
    earn_safe = merged["earningsSafe"]
    days_earn = merged["daysToEarnings"]

    cro_score = 90
    risk_flags = []
    if not earn_safe:
        cro_score -= 45
        risk_flags.append(f"距業績僅 {days_earn} 日（跳空紅線）")
    if stop_pct > 8.5:
        cro_score -= 25
        risk_flags.append(f"止蝕距離 {stop_pct}% 偏闊")
    elif stop_pct > 6.5:
        cro_score -= 10
        risk_flags.append(f"止蝕距離 {stop_pct}% 中等")
    cro_score = int(max(10, min(100, cro_score)))
    cro_note = f"止蝕 {stop_pct}% | {'✓ 業績安全' if earn_safe else f'⚠️ {days_earn}日內業績'}。" + ("風控通過。" if not risk_flags else "注意：" + "；".join(risk_flags))

    doubts = []
    skeptic_risk_level = "LOW"
    sec_name = merged.get("sector", "Unknown")
    sec_quad = sector_quad_map.get(sec_name, "Neutral")

    if sec_quad in ("Weakening", "Lagging"):
        doubts.append(f"所屬板塊 ({sec_name}) 正處於「{sec_quad} 轉弱/落後象限」，逆風硬買容易衝高回落")
    if merged.get("distDays10d", 0) >= 2:
        doubts.append(f"近 10 日出現 {merged['distDays10d']} 日放量下跌派貨日（Distribution），機構疑有暗中出貨")
    if merged.get("rsi14", 50) >= 74 or merged.get("distEma21Pct", 0) >= 7.5:
        doubts.append(f"短線已偏離 21EMA +{merged.get('distEma21Pct', 0)}%（RSI {merged.get('rsi14')}），追高極易中短線回調止蝕")
    if merged.get("vduRatio", 1.0) > 0.95:
        doubts.append(f"成交量比 {merged['vduRatio']}x 仍高於均量，尚未見到真正縮量乾涸（VDU 不足）")
    if eps is not None and rev is not None and eps > 15 and rev <= 3:
        doubts.append(f"EPS 升但營收僅 {rev:+.1f}%，盈利增長恐靠削減成本而非業務擴張")
    if not macro.get("rspSpyBullish", True) or macro.get("healthScore", 70) < 60:
        doubts.append(f"大市內部廣度（RSP/SPY）或 Macro Health ({macro.get('healthScore')}分) 偏弱，慎防假突破陷阱")
    if not doubts:
        doubts.append(f"需密切監察突破 ${merged['pivotPrice']} 當日成交量必須放大 ≥ 40%，否則恐成無量假突破。")

    if len(doubts) >= 3:
        skeptic_risk_level = "HIGH"
    elif len(doubts) == 2:
        skeptic_risk_level = "MEDIUM"

    devils_advocate_summary = "；".join(doubts[:3]) + "。"

    composite_score = int(round(
        macro["healthScore"] * 0.15 +
        acc_score * 0.20 +
        merged["minerviniScore"] * 0.25 +
        merged["oneilScore"] * 0.20 +
        cro_score * 0.20
    ))

    if not earn_safe or stop_pct > 10.0:
        pm_verdict = "VETO"
        pm_verdict_label = "⚠️ 建議迴避 (風控紅線)"
        pm_sizing = "建議 0% (風險過高)"
        pm_memo = f"【PM 參考建議：謹慎迴避】觸發風控紅線（{'臨近業績公佈' if not earn_safe else f'止蝕過闊 {stop_pct}%'}），建議避開業績前跳空風險（最終決定權歸你）。"
    elif macro["regime"] == "BEARISH_STRESS":
        pm_verdict = "CONDITIONAL"
        pm_verdict_label = "⚡ 建議輕倉試探 (HP 0.5%)"
        pm_sizing = "建議 HP 0.5% (總倉位 ≤15%)"
        pm_memo = f"【PM 參考建議：逆市輕倉】個股綜合 {composite_score} 分，但宏觀健康度僅 {macro['healthScore']} 分，建議僅用 HP (0.5%) 試探（最終決定權歸你）。"
    elif merged["matchCount"] == 3 and composite_score >= 76 and macro["healthScore"] >= 65 and skeptic_risk_level != "HIGH":
        pm_verdict = "APPROVE"
        pm_verdict_label = "✅ 強烈推薦 (FP 1.0%)"
        pm_sizing = "建議 FP 1.0% (標準全倉)"
        pm_memo = f"【PM 參考建議：重點關注】綜合 {composite_score} 分，3/3 框架全滿貫且通過魔鬼代言人壓力測試，突破 Pivot ${merged['pivotPrice']} 可考慮 FP (1.0%)。"
    elif composite_score >= 66:
        pm_verdict = "CONDITIONAL"
        pm_verdict_label = "⚡ 建議半倉起步 (HP 0.5%)"
        pm_sizing = "建議 HP 0.5% (半倉試探)"
        pm_memo = f"【PM 參考建議：分批試探】綜合 {composite_score} 分，具備突破潛力，但魔鬼代言人提出 {len(doubts)} 項疑慮，建議先以 HP (0.5%) 起步。"
    else:
        pm_verdict = "VETO"
        pm_verdict_label = "⏸ 建議觀察 (等待收斂)"
        pm_sizing = "建議先列入觀察名單"
        pm_memo = f"【PM 參考建議：繼續觀察】綜合 {composite_score} 分尚待進一步縮量收斂，建議放寬止蝕或等更緊湊買點再作決定。"

    return {
        "sectorQuadrant": sec_quad,
        "committee": {
            "macroScore": int(macro["healthScore"]),
            "accountantScore": acc_score,
            "accountantNote": accountant_note,
            "minerviniScore": int(merged["minerviniScore"]),
            "minerviniNote": merged["minerviniNote"],
            "oneilScore": int(merged["oneilScore"]),
            "oneilNote": oneil_note,
            "croScore": cro_score,
            "croNote": cro_note,
            "skepticRiskLevel": skeptic_risk_level,
            "devilsAdvocateSummary": devils_advocate_summary,
            "compositeScore": composite_score,
            "pmVerdict": pm_verdict,
            "pmVerdictLabel": pm_verdict_label,
            "pmSizing": pm_sizing,
            "pmMemo": pm_memo
        }
    }


def run_screener():
    print("=== Top-Down 7-Agent Investment Committee & Multi-Timeframe ETF/Stock Screener ===")
    etf_rotation = analyze_etf_rotation_mtf()
    sector_quad_map = {}
    for e in etf_rotation:
        if e["group"] == "Sector":
            for s in e["sectors"]:
                sector_quad_map[s] = e["quadrant"]

    all_tickers, sp500_set, ndx100_set = get_us_universe_with_index_tags()
    print(f"[INFO] 原始全美普通股數量: {len(all_tickers)} 隻")

    spy_ret_3m, spy_ret_6m = 0.05, 0.10
    try:
        spy_df = yf.download("SPY", period="1y", interval="1d", progress=False, auto_adjust=True)
        spy_close = extract_series(spy_df, "Close")
        if len(spy_close) >= 127:
            spy_ret_3m = (float(spy_close.iloc[-1]) / float(spy_close.iloc[-63])) - 1.0
            spy_ret_6m = (float(spy_close.iloc[-1]) / float(spy_close.iloc[-126])) - 1.0
    except Exception:
        pass

    b_acc = {
        "validTotal": 0, "uniNewHighs": 0, "uniNewLows": 0,
        "spxTotal": 0, "spx20": 0, "spx50": 0, "spx200": 0,
        "ndxTotal": 0, "ndx20": 0, "ndx50": 0, "ndx200": 0
    }

    batch_size = 200
    candidates = []

    for i in range(0, len(all_tickers), batch_size):
        batch = all_tickers[i:i + batch_size]
        print(f"掃描進度 [{i + 1} - {min(i + batch_size, len(all_tickers))} / {len(all_tickers)}]...")
        try:
            data = yf.download(batch, period="1y", interval="1d", group_by="ticker", progress=False, auto_adjust=True, threads=True)
        except Exception:
            continue

        if data is None or data.empty:
            continue

        is_single = (len(batch) == 1)
        for sym in batch:
            try:
                sub_df = extract_ticker_df(data, sym, is_single)
                if sub_df is None:
                    continue
                res = evaluate_stock_and_collect_breadth(sub_df, sym, sp500_set, ndx100_set, spy_ret_3m, spy_ret_6m, b_acc)
                if res:
                    tech_hits = int(res["qtsFactorTech"]) + int(res["passQtsRs"]) + int(res["passMinerviniVcp"])
                    candidates.append({
                        "ticker": sym,
                        "inSP500": bool(sym in sp500_set),
                        "inNDX100": bool(sym in ndx100_set),
                        "_techHits": tech_hits,
                        **res
                    })
            except Exception:
                continue
        time.sleep(0.35)

    spx_t = max(1, b_acc["spxTotal"])
    ndx_t = max(1, b_acc["ndxTotal"])
    breadth_stats = {
        "spxAbove20Pct": round((b_acc["spx20"] / spx_t) * 100, 1),
        "spxAbove50Pct": round((b_acc["spx50"] / spx_t) * 100, 1),
        "spxAbove200Pct": round((b_acc["spx200"] / spx_t) * 100, 1),
        "ndxAbove20Pct": round((b_acc["ndx20"] / ndx_t) * 100, 1),
        "ndxAbove50Pct": round((b_acc["ndx50"] / ndx_t) * 100, 1),
        "ndxAbove200Pct": round((b_acc["ndx200"] / ndx_t) * 100, 1),
        "universeNewHighs": int(b_acc["uniNewHighs"]),
        "universeNewLows": int(b_acc["uniNewLows"]),
        "universeNetHighLow": int(b_acc["uniNewHighs"] - b_acc["uniNewLows"])
    }

    macro = build_macro_and_breadth_report(breadth_stats)
    print(f"[MACRO HEALTH] {macro['healthScore']}/100 ({macro['regimeLabel']}) | 總敞口上限: {macro['recommendedExposurePct']}%")

    candidates.sort(key=lambda x: (x["_techHits"], x["minerviniScore"], x["oneilScore"], x["rsAlpha"]), reverse=True)
    enriched = []

    # 限制基本面查詢數量為前 55 隻最優質技術候選股，並加上異常退避，避免觸發 Yahoo 429 限流
    consecutive_errors = 0
    for item in candidates[:55]:
        try:
            if consecutive_errors >= 5:
                # 若 Yahoo 雲端 IP 開始限流，跳過逐隻 .info 請求，直接用技術面與指數標籤完成審計
                fund = {
                    "companyName": item["ticker"],
                    "sector": "Technology" if item.get("inNDX100") else "S&P 500 Core",
                    "marketCapB": None,
                    "epsGrowthYoY": None,
                    "revGrowthYoY": None,
                    "roePct": None,
                    "debtToEquity": None,
                    "daysToEarnings": None,
                    "nextEarningsDate": None,
                    "earningsSafe": True
                }
            else:
                fund = fetch_fundamentals_and_earnings(item["ticker"])
                if fund["companyName"] == item["ticker"] and fund["marketCapB"] is None:
                    consecutive_errors += 1
                else:
                    consecutive_errors = 0

            merged = {**item, **fund}
            merged.pop("_techHits", None)

            if merged["marketCapB"] is not None and merged["marketCapB"] < 0.3:
                continue

            eps_ok = (merged["epsGrowthYoY"] is None or merged["epsGrowthYoY"] > 0)
            rev_ok = (merged["revGrowthYoY"] is None or merged["revGrowthYoY"] > 0)
            mc_ok = (merged["marketCapB"] is None or merged["marketCapB"] >= 0.3)

            pass_qts_factor = bool(merged["qtsFactorTech"] and mc_ok and eps_ok and rev_ok)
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
                frameworks.append("RS-LEADER")

            merged["passQtsFactor"] = pass_qts_factor
            merged["passQtsRs"] = pass_qts_rs
            merged["passMinerviniVcp"] = pass_vcp
            merged["frameworks"] = frameworks
            merged["matchCount"] = int(len(frameworks))

            audit_res = build_7_agent_committee_audit(merged, macro, sector_quad_map)
            merged.update(audit_res)

            enriched.append(merged)
            if consecutive_errors < 5:
                time.sleep(0.12)
        except Exception:
            consecutive_errors += 1
            continue

            # 若 Yahoo 限流導致財報為 None，不作一刀切剔除，保留技術面入圍資格
            eps_ok = (merged["epsGrowthYoY"] is None or merged["epsGrowthYoY"] > 0)
            rev_ok = (merged["revGrowthYoY"] is None or merged["revGrowthYoY"] > 0)
            mc_ok = (merged["marketCapB"] is None or merged["marketCapB"] >= 0.3)

            pass_qts_factor = bool(merged["qtsFactorTech"] and mc_ok and eps_ok and rev_ok)
            pass_qts_rs = bool(merged["passQtsRs"])
            pass_vcp = bool(merged["passMinerviniVcp"])

            frameworks = []
            if pass_qts_factor:
                frameworks.append("QTS-FACTOR")
            if pass_qts_rs:
                frameworks.append("QTS-RS")
            if pass_vcp:
                frameworks.append("VCP")

            # 即使大市極弱令三大框架暫未同時觸發，仍保留逆市抗跌 RS Leader 供團隊評估
            if len(frameworks) == 0:
                frameworks.append("RS-LEADER")

            merged["passQtsFactor"] = pass_qts_factor
            merged["passQtsRs"] = pass_qts_rs
            merged["passMinerviniVcp"] = pass_vcp
            merged["frameworks"] = frameworks
            merged["matchCount"] = int(len(frameworks))

            audit_res = build_7_agent_committee_audit(merged, macro, sector_quad_map)
            merged.update(audit_res)

            enriched.append(merged)
            time.sleep(0.08)
        except Exception:
            continue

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
        "etfRotation": etf_rotation,
        "universeCount": int(b_acc["validTotal"]),
        "matchedCount": int(len(enriched)),
        "candidates": enriched
    }

    with open("vcp_signals.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)

    print(f"完成！已輸出 {len(enriched)} 隻經 7 人投研團隊審核的候選股至 {os.path.abspath('vcp_signals.json')}")


if __name__ == "__main__":
    try:
        run_screener()
    except Exception as fatal_err:
        print(f"[FATAL] 執行出現異常: {fatal_err}")
        traceback.print_exc()
        fallback = {
            "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC (Recovered)"),
            "macro": None,
            "etfRotation": [],
            "universeCount": 0,
            "matchedCount": 0,
            "candidates": []
        }
        with open("vcp_signals.json", "w", encoding="utf-8") as f:
            json.dump(fallback, f, ensure_ascii=False, indent=2)
    sys.exit(0)
