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
        if df_all is None or df_all.empty:
            return []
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
                    quadrant = "Leading"
                    quad_label = "🟢 Leading 領先"
                elif rs_ratio < 100.0 and rs_momentum >= 100.0:
                    quadrant = "Improving"
                    quad_label = "🔵 Improving 轉強"
                elif rs_ratio >= 100.0 and rs_momentum < 100.0:
                    quadrant = "Weakening"
                    quad_label = "🟡 Weakening 轉弱"
                else:
                    quadrant = "Lagging"
                    quad_label = "🔴 Lagging 落後"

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

        def get_close(sym):
            sub = m_df[sym] if isinstance(m_df.columns, pd.MultiIndex) and sym in m_df.columns.get_level_values(0) else None
            return sub["Close"].dropna() if sub is not None else pd.Series(dtype=float)

        spy_c = get_close("SPY")
        qqq_c = get_close("QQQ")
        rsp_c = get_close("RSP")
        sphb_c = get_close("SPHB")
        splv_c = get_close("SPLV")
        vix_c = get_close("^VIX")
        vix3m_c = get_close("^VIX3M")

        if len(spy_c) >= 200:
            spy50 = bool(float(spy_c.iloc[-1]) > float(spy_c.rolling(50).mean().iloc[-1]))
            spy200 = bool(float(spy_c.iloc[-1]) > float(spy_c.rolling(200).mean().iloc[-1]))
        if len(qqq_c) >= 50:
            qqq50 = bool(float(qqq_c.iloc[-1]) > float(qqq_c.rolling(50).mean().iloc[-1]))
        if len(vix_c) > 0:
            vix_val = round(float(vix_c.iloc[-1]), 2)
        if len(vix3m_c) > 0:
            vix3m_val = round(float(vix3m_c.iloc[-1]), 2)
        if vix_val and vix3m_val and vix3m_val > 0:
            vix_term_ratio = round(vix_val / vix3m_val, 3)

        if len(rsp_c) >= 25 and len(spy_c) >= 25:
            ratio_rs = (rsp_c / spy_c).dropna()
            rsp_spy_bull = bool(float(ratio_rs.iloc[-1]) >= float(ratio_rs.rolling(20).mean().iloc[-1]))

        if len(sphb_c) >= 25 and len(splv_c) >= 25:
            ratio_hb = (sphb_c / splv_c).dropna()
            sphb_splv_bull = bool(float(ratio_hb.iloc[-1]) >= float(ratio_hb.rolling(20).mean().iloc[-1]))
    except Exception as e:
        print(f"[WARN] 指數與比率指標異常: {e}")

    hy_oas, hy_chg, fred_date = fetch_fred_latest_value("BAMLH0A0HYM2")
    aaa_oas, _, _ = fetch_fred_latest_value("BAMLC0A1CAAA")
    bbb_oas, _, _ = fetch_fred_latest_value("BAMLC0A4CBBB")
    ccc_oas, ccc_chg, _ = fetch_fred_latest_value("BAMLH0A3HYC")
    ccc_aaa_spread = round(ccc_oas - aaa_oas, 2) if (ccc_oas is not None and aaa_oas is not None) else None

    fg_score, fg_rating = fetch_cnn_fear_and_greed()
    if fg_score is None:
        base_fg = breadth_stats.get("spxAbove50Pct", 55.0)
        if vix_val:
            base_fg = base_fg * 0.65 + max(0, min(100, (32 - vix_val) * 3.8)) * 0.35
        fg_score = round(max(5, min(95, base_fg)), 1)
        fg_rating = "Extreme Greed" if fg_score >= 75 else ("Greed" if fg_score >= 56 else ("Neutral" if fg_score >= 45 else ("Fear" if fg_score >= 25 else "Extreme Fear")))

    score = 50.0
    spx50_pct = breadth_stats.get("spxAbove50Pct", 50.0)
    ndx50_pct = breadth_stats.get("ndxAbove50Pct", 50.0)
    avg_b50 = (spx50_pct + ndx50_pct) / 2.0
    score += (avg_b50 - 50.0) * 0.36

    net_nh_nl = breadth_stats.get("universeNetHighLow", 0)
    score += max(-12.0, min(12.0, net_nh_nl / 15.0))

    if vix_val is not None:
        if vix_val < 16:
            score += 8
        elif vix_val > 25:
            score -= 12
        elif vix_val > 20:
            score -= 6
    if vix_term_ratio is not None:
        if vix_term_ratio > 1.02:
            score -= 10
        elif vix_term_ratio < 0.92:
            score += 6

    if hy_oas is not None:
        if hy_oas < 3.5:
            score += 8
        elif hy_oas > 5.0:
            score -= 12
        elif hy_oas > 4.2:
            score -= 6
        if hy_chg is not None and hy_chg > 0.25:
            score -= 5

    score += 5 if rsp_spy_bull else -5
    score += 5 if sphb_splv_bull else -5

    health_score = int(round(max(5, min(100, score))))

    if health_score >= 78:
        regime = "STRONG_BULL"
        regime_label = "🟢 強勢牛市 (Risk-On Expansion)"
        exp_cap = 100
        sizing = "FP (1.0% 標準全倉)"
        directive = f"✅【PM 強勢進攻指令】Macro Health {health_score}/100，市寬與信用利差全面健康，組合總敞口上限可開至 85%–100%，優先對 Leading 賽道 3/3 全滿貫股執行 FP (1.0%) 突破買入。"
    elif health_score >= 60:
        regime = "SELECTIVE_UPTREND"
        regime_label = "🟡 結構性牛市 (Selective Uptrend)"
        exp_cap = 70
        sizing = "FP (1.0%) 精選 / HP (0.5%) 試探"
        directive = f"⚡【PM 精選輪動指令】Macro Health {health_score}/100，大市維持上升但板塊分化，總敞口上限建議控制在 60%–70%。僅限買入 Leading 賽道龍頭，其餘一律減半倉 HP (0.5%)。"
    elif health_score >= 42:
        regime = "CHOPPY_DIVERGENCE"
        regime_label = "🟠 震盪背離市況 (Choppy / Internal Divergence)"
        exp_cap = 40
        sizing = "HP (0.5% 強制半倉)"
        directive = f"⚠️【PM 震盪控倉指令】Macro Health {health_score}/100，市場廣度或期限結構出現背離訊號，立即將總敞口壓縮至 40% 以內，所有新開倉強制縮減為 HP (0.5%) 半倉並收緊止蝕。"
    else:
        regime = "BEARISH_STRESS"
        regime_label = "🔴 熊市調整 / 信用收緊 (Bearish Defense)"
        exp_cap = 15
        sizing = "現金防守 / 僅限 0.25%–0.5% 極輕倉"
        directive = f"🚨【PM 熊市防守指令】Macro Health 跌至 {health_score}/100，市寬惡化或信用利差擴闊，請將總敞口降至 15% 以下保留現金，弱勢持倉逢反彈減磅，切勿逆勢重倉！"

    economist_summary = (
        f"SPX >50MA 市寬 {breadth_stats.get('spxAbove50Pct', 0)}% | 全池新高減新低 {net_nh_nl:+d} | "
        f"VIX {vix_val or 'N/A'} (期限比 {vix_term_ratio or 'N/A'}) | HYOAS {hy_oas or 'N/A'}% | 恐懼貪婪 {fg_score} ({fg_rating})。"
    )

    return {
        "healthScore": health_score,
        "regime": regime,
        "regimeLabel": regime_label,
        "recommendedExposurePct": exp_cap,
        "recommendedSizing": sizing,
        "pmPortfolioDirective": directive,
        "economistSummary": economist_summary,
        "spyAbove50": spy50,
        "spyAbove200": spy200,
        "qqqAbove50": qqq50,
        "vix": vix_val,
        "vix3m": vix3m_val,
        "vixTermRatio": vix_term_ratio,
        "hyOas": hy_oas,
        "hyOasChange": hy_chg,
        "aaaOas": aaa_oas,
        "bbbOas": bbb_oas,
        "cccOas": ccc_oas,
        "cccAaaSpread": ccc_aaa_spread,
        "fredDate": fred_date,
        "fearGreedScore": fg_score,
        "fearGreedRating": fg_rating,
        "rspSpyBullish": rsp_spy_bull,
        "sphbSplvBullish": sphb_splv_bull,
        "breadth": breadth_stats
    }


# ==================== 3. 全美股池與市寬計算 ====================
def get_us_universe_with_index_tags():
    headers = {"User-Agent": "Mozilla/5.0"}
    sp500_set = set()
    ndx100_set = set()
    all_tickers = set()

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


# ==================== 4. 個股技術分析 + 雙分析師 + 魔鬼代言人 ====================
def compute_rsi_and_
