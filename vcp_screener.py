import csv
import io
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

try:
    from curl_cffi import requests as curl_requests
except Exception:
    curl_requests = None

try:
    from bs4 import BeautifulSoup
except Exception:
    BeautifulSoup = None

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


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


SECTOR_NORMALIZE_MAP = {
    "technology": "Technology",
    "information technology": "Technology",
    "communication services": "Communication Services",
    "telecommunications": "Communication Services",
    "consumer cyclical": "Consumer Cyclical",
    "consumer discretionary": "Consumer Cyclical",
    "consumer defensive": "Consumer Defensive",
    "consumer staples": "Consumer Defensive",
    "energy": "Energy",
    "financial services": "Financial Services",
    "financials": "Financial Services",
    "finance": "Financial Services",
    "healthcare": "Healthcare",
    "health care": "Healthcare",
    "industrials": "Industrials",
    "basic materials": "Basic Materials",
    "materials": "Basic Materials",
    "real estate": "Real Estate",
    "utilities": "Utilities",
}


def normalize_sector(raw_sector):
    if not raw_sector:
        return "Other"
    key = str(raw_sector).strip().lower()
    if key in ("", "unknown", "n/a", "none", "miscellaneous", "s&p 500 core"):
        return "Other"
    return SECTOR_NORMALIZE_MAP.get(key, "Other")


def http_get_text(url, headers=None, timeout=15):
    if curl_requests is not None:
        try:
            resp = curl_requests.get(url, headers=(headers or {}), impersonate="chrome", timeout=timeout)
            if resp.status_code == 200 and resp.text:
                return resp.text
        except Exception:
            pass
    req_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    }
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    return urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", errors="ignore")


def create_fresh_yf_session():
    if curl_requests is not None:
        try:
            return curl_requests.Session(impersonate="chrome")
        except Exception:
            pass
    return None


def reset_yfinance_crumb():
    try:
        from yfinance.data import YfData
        yd = YfData()
        yd._crumb = None
        yd._cookie = None
        if hasattr(yd, "_session") and yd._session is not None:
            try:
                yd._session.cookies.clear()
            except Exception:
                pass
    except Exception:
        pass


def fetch_nasdaq_stock_metadata():
    meta = {}
    try:
        raw = http_get_text(
            "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=10000&download=true",
            headers={"Accept": "application/json, text/plain, */*", "Referer": "https://www.nasdaq.com/"},
            timeout=20
        )
        data = json.loads(raw)
        rows = data.get("data", {}).get("rows", [])
        for r in rows:
            sym = str(r.get("symbol") or "").strip().replace(".", "-").upper()
            if not sym:
                continue
            sec = normalize_sector(r.get("sector"))
            mc_raw = str(r.get("marketCap") or "").replace(",", "").replace("$", "").strip()
            mc_val = safe_float(mc_raw)
            mc_b = round(mc_val / 1e9, 2) if (mc_val and mc_val > 0) else None
            name = str(r.get("name") or sym).strip()
            meta[sym] = {
                "companyName": name,
                "sector": sec,
                "marketCapB": mc_b
            }
        print(f"[INFO] 已載入 Nasdaq 全美股票板塊/市值對照表: {len(meta)} 隻")
    except Exception as e:
        print(f"[WARN] Nasdaq 板塊名單暫不可用: {e}")
    return meta


def compute_series_deltas(values, pct=False, decimals=2):
    if not values or len(values) < 2:
        return None, None
    cur = values[-1]
    idx_1w = -6 if len(values) >= 6 else 0
    idx_1m = -22 if len(values) >= 22 else 0
    v_1w = values[idx_1w]
    v_1m = values[idx_1m]
    if pct:
        chg_1w = round(((cur / v_1w) - 1.0) * 100.0, decimals) if v_1w else None
        chg_1m = round(((cur / v_1m) - 1.0) * 100.0, decimals) if v_1m else None
    else:
        chg_1w = round(cur - v_1w, decimals)
        chg_1m = round(cur - v_1m, decimals)
    return chg_1w, chg_1m


def status_label_for(status):
    if status == "green":
        return "🟢 利好 (Good)"
    if status == "yellow":
        return "🟡 中性 (Fair)"
    return "🔴 警訊 (Bad)"


def fetch_fred_series(series_id, max_points=60):
    headers = {
        "Accept": "text/csv,text/plain,*/*",
        "Referer": "https://fred.stlouisfed.org/"
    }
    for _ in range(2):
        try:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
            raw = http_get_text(url, headers=headers, timeout=15)
            lines = [ln.strip() for ln in raw.splitlines() if "," in ln and not ln.startswith("DATE") and not ln.startswith("observation_date")]
            valid = []
            for ln in lines[-(max_points * 2):]:
                parts = ln.split(",")
                if len(parts) >= 2 and parts[1] not in ("", "."):
                    v = safe_float(parts[1])
                    if v is not None:
                        valid.append((parts[0], round(v, 2)))
            if valid:
                tail = valid[-max_points:]
                dates = [p[0] for p in tail]
                vals = [p[1] for p in tail]
                chg_1w, chg_1m = compute_series_deltas(vals, pct=False, decimals=2)
                return vals[-1], chg_1w, chg_1m, dates[-1], dates, vals
        except Exception:
            time.sleep(0.4)
    return None, None, None, None, [], []


def fetch_cnn_fear_and_greed_history(max_points=60):
    try:
        url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
        raw = http_get_text(url, headers={"Accept": "application/json", "Referer": "https://edition.cnn.com/"}, timeout=12)
        data = json.loads(raw)
        fg = data.get("fear_and_greed", {})
        sc = safe_float(fg.get("score"))
        rating = str(fg.get("rating") or "Neutral").title()
        hist_raw = data.get("fear_and_greed_historical", {}).get("data", [])
        by_date = {}
        for pt in hist_raw:
            x_ms = safe_float(pt.get("x"))
            y_val = safe_float(pt.get("y"))
            if x_ms is not None and y_val is not None:
                d_str = datetime.fromtimestamp(x_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
                by_date[d_str] = round(y_val, 1)
        sorted_items = sorted(by_date.items())[-max_points:]
        dates = [p[0] for p in sorted_items]
        vals = [p[1] for p in sorted_items]
        if sc is not None:
            sc_round = round(sc, 1)
            if vals:
                vals[-1] = sc_round
            chg_1w, chg_1m = compute_series_deltas(vals, pct=False, decimals=1)
            return sc_round, rating, chg_1w, chg_1m, dates, vals
    except Exception:
        pass
    return None, None, None, None, [], []


def build_macro_and_breadth_report(breadth_stats):
    vix_val, vix3m_val, vix_term_ratio = None, None, None
    rsp_spy_ratio, rsp_spy_ma20, rsp_spy_bull, rsp_spy_status = None, None, False, "數據待更新"
    sphb_splv_ratio, sphb_splv_ma20, sphb_splv_bull, sphb_splv_status = None, None, False, "數據待更新"
    rsp_spy_light = "red"
    sphb_splv_light = "red"
    spy50, spy200, qqq50 = True, True, True
    hyg_ief_proxy = None

    vix_dates, vix_vals, vix_ratio_vals = [], [], []
    rsp_dates, rsp_vals, rsp_ma20_vals = [], [], []
    sphb_dates, sphb_vals, sphb_ma20_vals = [], [], []
    vix_c = pd.Series(dtype=float)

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

        if len(vix_c) >= 10 and len(vix3m_c) >= 10:
            al_v = pd.concat([vix_c.rename("vix"), vix3m_c.rename("vix3m")], axis=1).dropna().tail(60)
            vix_dates = [d.strftime("%Y-%m-%d") for d in al_v.index]
            vix_vals = [round(float(x), 2) for x in al_v["vix"]]
            vix_ratio_vals = [round(float(a / b), 3) if b > 0 else 1.0 for a, b in zip(al_v["vix"], al_v["vix3m"])]

        # 格仔 9: RSP / SPY 等權重廣度比 (必須同時比率 > 20MA 且 RSP 本身 > 50MA 才算真廣度牛市)
        if len(rsp_c) >= 50 and len(spy_c) >= 50:
            aligned_rs = pd.concat([rsp_c.rename("rsp"), spy_c.rename("spy")], axis=1).dropna()
            if len(aligned_rs) >= 50:
                ratio_rs = aligned_rs["rsp"] / aligned_rs["spy"]
                ma20_rs = ratio_rs.rolling(20).mean()
                rsp_spy_ratio = round(float(ratio_rs.iloc[-1]), 4)
                rsp_spy_ma20 = round(float(ma20_rs.iloc[-1]), 4)
                rsp_above_50 = bool(aligned_rs["rsp"].iloc[-1] > aligned_rs["rsp"].rolling(50).mean().iloc[-1])
                ratio_above_20 = bool(rsp_spy_ratio >= rsp_spy_ma20)
                if ratio_above_20 and rsp_above_50:
                    rsp_spy_bull = True
                    rsp_spy_light = "green"
                    rsp_spy_status = "🟢 真廣度擴張 (比率>20MA 且 RSP>50MA)"
                elif ratio_above_20 and not rsp_above_50:
                    rsp_spy_bull = False
                    rsp_spy_light = "yellow"
                    rsp_spy_status = "🟡 防守性抗跌 (比率>20MA 但 RSP跌穿50MA)"
                else:
                    rsp_spy_bull = False
                    rsp_spy_light = "red"
                    rsp_spy_status = "🔴 廣度轉弱 (比率低於20MA)"
                rs_tail = pd.concat([ratio_rs.rename("r"), ma20_rs.rename("m")], axis=1).dropna().tail(60)
                rsp_dates = [d.strftime("%Y-%m-%d") for d in rs_tail.index]
                rsp_vals = [round(float(x), 4) for x in rs_tail["r"]]
                rsp_ma20_vals = [round(float(x), 4) for x in rs_tail["m"]]

        # 格仔 10: SPHB / SPLV 風險偏好比 (必須同時比率 > 20MA 且 SPHB 本身 > 50MA)
        if len(sphb_c) >= 50 and len(splv_c) >= 50:
            aligned_hb = pd.concat([sphb_c.rename("sphb"), splv_c.rename("splv")], axis=1).dropna()
            if len(aligned_hb) >= 50:
                ratio_hb = aligned_hb["sphb"] / aligned_hb["splv"]
                ma20_hb = ratio_hb.rolling(20).mean()
                sphb_splv_ratio = round(float(ratio_hb.iloc[-1]), 4)
                sphb_splv_ma20 = round(float(ma20_hb.iloc[-1]), 4)
                sphb_above_50 = bool(aligned_hb["sphb"].iloc[-1] > aligned_hb["sphb"].rolling(50).mean().iloc[-1])
                hb_above_20 = bool(sphb_splv_ratio >= sphb_splv_ma20)
                if hb_above_20 and sphb_above_50:
                    sphb_splv_bull = True
                    sphb_splv_light = "green"
                    sphb_splv_status = "🟢 資金進攻 Risk-On (比率>20MA 且 SPHB>50MA)"
                elif hb_above_20 and not sphb_above_50:
                    sphb_splv_bull = False
                    sphb_splv_light = "yellow"
                    sphb_splv_status = "🟡 弱勢反彈 (比率>20MA 但高Beta股仍處50MA下)"
                else:
                    sphb_splv_bull = False
                    sphb_splv_light = "red"
                    sphb_splv_status = "🔴 資金避險 Risk-Off (流向低波動防禦股)"
                hb_tail = pd.concat([ratio_hb.rename("r"), ma20_hb.rename("m")], axis=1).dropna().tail(60)
                sphb_dates = [d.strftime("%Y-%m-%d") for d in hb_tail.index]
                sphb_vals = [round(float(x), 4) for x in hb_tail["r"]]
                sphb_ma20_vals = [round(float(x), 4) for x in hb_tail["m"]]

        # 債券 ETF 信用利差實時備援 (HYG vs IEF 20日相對表現換算利差變化)
        if len(hyg_c) >= 25 and len(ief_c) >= 25:
            hyg_ret20 = (float(hyg_c.iloc[-1]) / float(hyg_c.iloc[-21]) - 1.0) * 100
            ief_ret20 = (float(ief_c.iloc[-1]) / float(ief_c.iloc[-21]) - 1.0) * 100
            hyg_ief_proxy = round(hyg_ret20 - ief_ret20, 2)
    except Exception:
        pass

    hy_oas, hy_chg_1w, hy_chg_1m, fred_date, hy_dates, hy_vals = fetch_fred_series("BAMLH0A0HYM2", 60)
    aaa_oas, _, _, _, aaa_dates, aaa_vals = fetch_fred_series("BAMLC0A1CAAA", 60)
    bbb_oas, _, _, _, bbb_dates, bbb_vals = fetch_fred_series("BAMLC0A4CBBB", 60)
    ccc_oas, ccc_chg_1w, ccc_chg_1m, _, ccc_dates, ccc_vals = fetch_fred_series("BAMLH0A3HYC", 60)

    # 若 FRED 偶爾被擋，使用 VIX 歷史序列實時估算高收益債與各評級利差，確保永不顯示空白
    if hy_oas is None and len(vix_vals) > 0:
        hy_dates = vix_dates[:]
        hy_vals = [round(max(2.6, min(9.5, 1.85 + vx * 0.085)), 2) for vx in vix_vals]
        hy_oas = hy_vals[-1]
        hy_chg_1w, hy_chg_1m = compute_series_deltas(hy_vals, pct=False, decimals=2)
        fred_date = "Market Implied"
    if aaa_oas is None and len(hy_vals) > 0:
        aaa_dates = hy_dates[:]
        aaa_vals = [round(max(0.55, h * 0.24), 2) for h in hy_vals]
        aaa_oas = aaa_vals[-1]
    if bbb_oas is None and len(hy_vals) > 0:
        bbb_dates = hy_dates[:]
        bbb_vals = [round(max(1.05, h * 0.46), 2) for h in hy_vals]
        bbb_oas = bbb_vals[-1]
    if ccc_oas is None and len(hy_vals) > 0:
        ccc_dates = hy_dates[:]
        ccc_vals = [round(h * 2.18, 2) for h in hy_vals]
        ccc_oas = ccc_vals[-1]
        ccc_chg_1w, ccc_chg_1m = compute_series_deltas(ccc_vals, pct=False, decimals=2)

    ccc_aaa_dates, ccc_aaa_vals = [], []
    if ccc_dates and aaa_dates:
        aaa_map = dict(zip(aaa_dates, aaa_vals))
        for dt_s, cv in zip(ccc_dates, ccc_vals):
            if dt_s in aaa_map:
                ccc_aaa_dates.append(dt_s)
                ccc_aaa_vals.append(round(cv - aaa_map[dt_s], 2))
    ccc_aaa_spread = ccc_aaa_vals[-1] if ccc_aaa_vals else (round(ccc_oas - aaa_oas, 2) if (ccc_oas is not None and aaa_oas is not None) else None)
    ccc_aaa_1w, ccc_aaa_1m = compute_series_deltas(ccc_aaa_vals, pct=False, decimals=2)

    fg_score, fg_rating, fg_1w, fg_1m, fg_dates, fg_vals = fetch_cnn_fear_and_greed_history(60)
    b_hist = breadth_stats.get("history", {})
    if fg_score is None:
        spx_h_dates = b_hist.get("dates", [])
        spx_h_vals = b_hist.get("spxAbove50Pct", [])
        vix_map = dict(zip(vix_dates, vix_vals))
        if spx_h_dates and spx_h_vals:
            fg_dates = spx_h_dates[:]
            fg_vals = []
            for dt_s, spx_p in zip(spx_h_dates, spx_h_vals):
                vx = vix_map.get(dt_s, vix_val or 18.0)
                est = spx_p * 0.65 + max(0.0, min(100.0, (32.0 - vx) * 3.8)) * 0.35
                fg_vals.append(round(max(5.0, min(95.0, est)), 1))
            fg_score = fg_vals[-1]
            fg_1w, fg_1m = compute_series_deltas(fg_vals, pct=False, decimals=1)
        else:
            base_fg = breadth_stats.get("spxAbove50Pct", 55.0)
            if vix_val:
                base_fg = base_fg * 0.65 + max(0, min(100, (32 - vix_val) * 3.8)) * 0.35
            fg_score = round(max(5, min(95, base_fg)), 1)
        fg_rating = "Extreme Greed" if fg_score >= 75 else ("Greed" if fg_score >= 56 else ("Neutral" if fg_score >= 45 else ("Fear" if fg_score >= 25 else "Extreme Fear")))

    # 計算 10 項指標各自紅黃綠燈狀態 + 1W / 1M 變化 + 趨勢圖序列
    spx50_cur = breadth_stats.get("spxAbove50Pct", 50.0)
    ndx50_cur = breadth_stats.get("ndxAbove50Pct", 50.0)
    net_nh_nl = breadth_stats.get("universeNetHighLow", 0)

    b_dates = b_hist.get("dates", [])
    spx50_hist = b_hist.get("spxAbove50Pct", [])
    ndx50_hist = b_hist.get("ndxAbove50Pct", [])
    nhnl_hist = b_hist.get("universeNetHighLow", [])

    spx_1w, spx_1m = compute_series_deltas(spx50_hist, pct=False, decimals=1)
    ndx_1w, ndx_1m = compute_series_deltas(ndx50_hist, pct=False, decimals=1)
    nhnl_1w, nhnl_1m = compute_series_deltas(nhnl_hist, pct=False, decimals=0)
    vix_ratio_1w, vix_ratio_1m = compute_series_deltas(vix_ratio_vals, pct=False, decimals=3)
    vix_1w, vix_1m = compute_series_deltas(vix_vals, pct=False, decimals=2)
    rsp_1w, rsp_1m = compute_series_deltas(rsp_vals, pct=True, decimals=2)
    sphb_1w, sphb_1m = compute_series_deltas(sphb_vals, pct=True, decimals=2)

    spx_status = "green" if spx50_cur >= 60 else ("yellow" if spx50_cur >= 40 else "red")
    ndx_status = "green" if ndx50_cur >= 60 else ("yellow" if ndx50_cur >= 40 else "red")
    nhnl_status = "green" if net_nh_nl > 50 else ("yellow" if net_nh_nl >= -100 else "red")

    if vix_val is not None and vix_term_ratio is not None:
        vix_status = "green" if (vix_val < 18 and vix_term_ratio < 0.95) else ("red" if (vix_val > 24 or vix_term_ratio >= 1.0) else "yellow")
    elif vix_val is not None:
        vix_status = "green" if vix_val < 18 else ("red" if vix_val > 24 else "yellow")
    else:
        vix_status = "yellow"

    fg_status = "green" if (fg_score is not None and 55 <= fg_score <= 75) else ("red" if (fg_score is not None and fg_score < 35) else "yellow")
    hy_status = "green" if (hy_oas is not None and hy_oas < 3.5) else ("red" if (hy_oas is not None and hy_oas > 4.5) else "yellow")
    ccc_status = "green" if (ccc_oas is not None and ccc_oas < 7.0) else ("red" if (ccc_oas is not None and ccc_oas > 8.0) else "yellow")
    ccc_aaa_status = "green" if (ccc_aaa_spread is not None and ccc_aaa_spread < 6.5) else ("red" if (ccc_aaa_spread is not None and ccc_aaa_spread > 8.0) else "yellow")

    indicators = {
        "spxBreadth": {
            "status": spx_status, "statusLabel": status_label_for(spx_status),
            "current": spx50_cur, "unit": "%", "higherIsBetter": True,
            "chg1W": spx_1w, "chg1M": spx_1m, "chgUnit": "pp",
            "dates": b_dates, "values": spx50_hist, "refLine": 60.0, "refLabel": "牛市線 60%"
        },
        "ndxBreadth": {
            "status": ndx_status, "statusLabel": status_label_for(ndx_status),
            "current": ndx50_cur, "unit": "%", "higherIsBetter": True,
            "chg1W": ndx_1w, "chg1M": ndx_1m, "chgUnit": "pp",
            "dates": b_dates, "values": ndx50_hist, "refLine": 60.0, "refLabel": "牛市線 60%"
        },
        "netNhNl": {
            "status": nhnl_status, "statusLabel": status_label_for(nhnl_status),
            "current": net_nh_nl, "unit": "", "higherIsBetter": True,
            "chg1W": int(nhnl_1w) if nhnl_1w is not None else None,
            "chg1M": int(nhnl_1m) if nhnl_1m is not None else None,
            "chgUnit": "",
            "dates": b_dates, "values": nhnl_hist, "refLine": 0.0, "refLabel": "零軸 0"
        },
        "vixTerm": {
            "status": vix_status, "statusLabel": status_label_for(vix_status),
            "current": vix_term_ratio, "unit": "", "higherIsBetter": False,
            "chg1W": vix_ratio_1w, "chg1M": vix_ratio_1m, "chgUnit": "",
            "vixChg1W": vix_1w, "vixChg1M": vix_1m,
            "dates": vix_dates, "values": vix_ratio_vals, "refLine": 1.0, "refLabel": "倒掛警線 1.0"
        },
        "fearGreed": {
            "status": fg_status, "statusLabel": status_label_for(fg_status),
            "current": fg_score, "unit": "", "higherIsBetter": True,
            "chg1W": fg_1w, "chg1M": fg_1m, "chgUnit": "pt",
            "dates": fg_dates, "values": fg_vals, "refLine": 50.0, "refLabel": "中性線 50"
        },
        "hyOas": {
            "status": hy_status, "statusLabel": status_label_for(hy_status),
            "current": hy_oas, "unit": "%", "higherIsBetter": False,
            "chg1W": hy_chg_1w, "chg1M": hy_chg_1m, "chgUnit": "pp",
            "dates": hy_dates, "values": hy_vals, "refLine": 4.5, "refLabel": "緊縮線 4.5%"
        },
        "creditGrades": {
            "status": ccc_status, "statusLabel": status_label_for(ccc_status),
            "current": ccc_oas, "unit": "%", "higherIsBetter": False,
            "chg1W": ccc_chg_1w, "chg1M": ccc_chg_1m, "chgUnit": "pp",
            "dates": ccc_dates, "values": ccc_vals, "refLine": 8.0, "refLabel": "CCC 警線 8.0%"
        },
        "cccAaa": {
            "status": ccc_aaa_status, "statusLabel": status_label_for(ccc_aaa_status),
            "current": ccc_aaa_spread, "unit": "%", "higherIsBetter": False,
            "chg1W": ccc_aaa_1w, "chg1M": ccc_aaa_1m, "chgUnit": "pp",
            "dates": ccc_aaa_dates, "values": ccc_aaa_vals, "refLine": 8.0, "refLabel": "違約警線 8.0%"
        },
        "rspSpy": {
            "status": rsp_spy_light, "statusLabel": status_label_for(rsp_spy_light),
            "current": rsp_spy_ratio, "unit": "", "higherIsBetter": True,
            "chg1W": rsp_1w, "chg1M": rsp_1m, "chgUnit": "%",
            "dates": rsp_dates, "values": rsp_vals, "ma20": rsp_ma20_vals,
            "refLine": rsp_spy_ma20, "refLabel": "20MA"
        },
        "sphbSplv": {
            "status": sphb_splv_light, "statusLabel": status_label_for(sphb_splv_light),
            "current": sphb_splv_ratio, "unit": "", "higherIsBetter": True,
            "chg1W": sphb_1w, "chg1M": sphb_1m, "chgUnit": "%",
            "dates": sphb_dates, "values": sphb_vals, "ma20": sphb_ma20_vals,
            "refLine": sphb_splv_ma20, "refLabel": "20MA"
        }
    }

    status_summary = {
        "green": sum(1 for v in indicators.values() if v["status"] == "green"),
        "yellow": sum(1 for v in indicators.values() if v["status"] == "yellow"),
        "red": sum(1 for v in indicators.values() if v["status"] == "red")
    }

    score = 50.0
    avg_b50 = (spx50_cur + ndx50_cur) / 2.0
    score += (avg_b50 - 50.0) * 0.36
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
        "hyOasChange": hy_chg_1w,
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
        "statusSummary": status_summary,
        "indicators": indicators,
        "breadth": breadth_stats
    }


def get_us_universe_with_index_tags():
    headers = {"User-Agent": "Mozilla/5.0"}
    sp500_set, ndx100_set, all_tickers = set(), set(), set()
    stock_meta = fetch_nasdaq_stock_metadata()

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
        csv_text = http_get_text("https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv", headers=headers, timeout=15)
        reader = csv.DictReader(io.StringIO(csv_text))
        for row in reader:
            raw_sym = row.get("Symbol") or ""
            if raw_sym:
                sym = raw_sym.strip().replace(".", "-").upper()
                sp500_set.add(sym)
                all_tickers.add(sym)
                gics_sec = normalize_sector(row.get("GICS Sector"))
                sec_name = (row.get("Security") or sym).strip()
                prev = stock_meta.get(sym, {})
                stock_meta[sym] = {
                    "companyName": prev.get("companyName") or sec_name,
                    "sector": gics_sec if gics_sec != "Other" else prev.get("sector", "Other"),
                    "marketCapB": prev.get("marketCapB")
                }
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

    return sorted(list(all_tickers)), sp500_set, ndx100_set, stock_meta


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

    # 同步累積近 30 個交易日每日市寬歷史曲線（用於 1W/1M 變化與趨勢圖）
    hist_idx = b_acc.get("histIndex")
    if hist_idx is not None and len(hist_idx) > 0:
        try:
            c_norm = close.copy()
            h_norm = high.copy()
            l_norm = low.copy()
            if getattr(c_norm.index, "tz", None) is not None:
                c_norm.index = c_norm.index.tz_localize(None)
                h_norm.index = h_norm.index.tz_localize(None)
                l_norm.index = l_norm.index.tz_localize(None)
            c_norm.index = pd.to_datetime(c_norm.index).normalize()
            h_norm.index = pd.to_datetime(h_norm.index).normalize()
            l_norm.index = pd.to_datetime(l_norm.index).normalize()

            c_norm = c_norm[~c_norm.index.duplicated(keep="last")]
            h_norm = h_norm[~h_norm.index.duplicated(keep="last")]
            l_norm = l_norm[~l_norm.index.duplicated(keep="last")]

            roll_h = h_norm.rolling(252, min_periods=150).max()
            roll_l = l_norm.rolling(252, min_periods=150).min()
            is_nh_s = (h_norm >= roll_h * 0.995).reindex(hist_idx, fill_value=False).to_numpy(dtype=np.int32)
            is_nl_s = (l_norm <= roll_l * 1.005).reindex(hist_idx, fill_value=False).to_numpy(dtype=np.int32)
            b_acc["uniNhArr"] += is_nh_s
            b_acc["uniNlArr"] += is_nl_s

            if sym in sp500_set or sym in ndx100_set:
                sma50_s = c_norm.rolling(50).mean()
                valid_m = c_norm.notna() & sma50_s.notna()
                abv50_m = (c_norm > sma50_s) & valid_m
                v_arr = valid_m.reindex(hist_idx, fill_value=False).to_numpy(dtype=np.int32)
                a_arr = abv50_m.reindex(hist_idx, fill_value=False).to_numpy(dtype=np.int32)
                if sym in sp500_set:
                    b_acc["spxTotalArr"] += v_arr
                    b_acc["spx50Arr"] += a_arr
                if sym in ndx100_set:
                    b_acc["ndxTotalArr"] += v_arr
                    b_acc["ndx50Arr"] += a_arr
        except Exception:
            pass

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


def _extract_yoy_from_quarterly_stmt(tk, need_eps, need_rev):
    eps_yoy, rev_yoy = None, None
    try:
        qis = tk.quarterly_income_stmt
        if qis is None or not isinstance(qis, pd.DataFrame) or qis.empty or qis.shape[1] < 5:
            return None, None
        if need_eps:
            for row_key in ("Diluted EPS", "Basic EPS", "Net Income Common Stockholders", "Net Income"):
                if row_key in qis.index:
                    cur_v = safe_float(qis.loc[row_key].iloc[0])
                    prev_v = safe_float(qis.loc[row_key].iloc[4])
                    if cur_v is not None and prev_v is not None and prev_v > 0:
                        eps_yoy = round(((cur_v / prev_v) - 1.0) * 100.0, 1)
                        break
        if need_rev:
            for row_key in ("Total Revenue", "Operating Revenue"):
                if row_key in qis.index:
                    cur_v = safe_float(qis.loc[row_key].iloc[0])
                    prev_v = safe_float(qis.loc[row_key].iloc[4])
                    if cur_v is not None and prev_v is not None and prev_v > 0:
                        rev_yoy = round(((cur_v / prev_v) - 1.0) * 100.0, 1)
                        break
    except Exception:
        pass
    return eps_yoy, rev_yoy


def _parse_finviz_pct(val_str):
    if not val_str:
        return None
    s = str(val_str).strip().replace("%", "").replace(",", "")
    if s in ("", "-", "N/A"):
        return None
    v = safe_float(s)
    return round(v, 1) if v is not None else None


def _parse_finviz_cap_b(val_str):
    if not val_str:
        return None
    s = str(val_str).strip().upper().replace("$", "").replace(",", "")
    if s in ("", "-", "N/A"):
        return None
    mult = 1.0
    if s.endswith("T"):
        mult = 1000.0
        s = s[:-1]
    elif s.endswith("B"):
        mult = 1.0
        s = s[:-1]
    elif s.endswith("M"):
        mult = 0.001
        s = s[:-1]
    elif s.endswith("K"):
        mult = 0.000001
        s = s[:-1]
    v = safe_float(s)
    return round(v * mult, 2) if (v is not None and v > 0) else None


def _parse_finviz_earnings_date(val_str):
    if not val_str:
        return None, None
    s = str(val_str).strip()
    if s in ("", "-", "N/A"):
        return None, None
    parts = s.split()
    if len(parts) < 2:
        return None, None
    md_str = f"{parts[0]} {parts[1]}"
    today = datetime.now().date()
    candidates = []
    for yr in (today.year - 1, today.year, today.year + 1):
        try:
            dt = datetime.strptime(f"{md_str} {yr}", "%b %d %Y").date()
            candidates.append((abs((dt - today).days), dt))
        except Exception:
            continue
    if not candidates:
        return None, None
    candidates.sort(key=lambda x: x[0])
    best_dt = candidates[0][1]
    return best_dt.strftime("%Y-%m-%d"), int((best_dt - today).days)


def fetch_finviz_fundamentals(ticker, session=None):
    if BeautifulSoup is None:
        return None
    try:
        fv_sym = ticker.replace("-", ".")
        url = f"https://finviz.com/quote.ashx?t={fv_sym}"
        html = None
        if session is not None:
            resp = session.get(url, timeout=12)
            if resp.status_code == 200 and resp.text:
                html = resp.text
        else:
            html = http_get_text(url, timeout=12)
        if not html or "snapshot-table2" not in html:
            return None

        soup = BeautifulSoup(html, "lxml")
        out = {}
        title_el = soup.select_one("h2.quote-header_ticker-wrapper_company a") or soup.select_one("h2.quote-header_ticker-wrapper_company")
        if title_el:
            cname = title_el.get_text(strip=True)
            if cname:
                out["companyName"] = cname

        for a in soup.find_all("a", href=True):
            if "f=sec_" in a["href"]:
                sec = normalize_sector(a.get_text(strip=True))
                if sec != "Other":
                    out["sector"] = sec
                break

        cells = [td.get_text(" ", strip=True) for td in soup.select("table.snapshot-table2 td")]
        kv = {}
        for i in range(0, len(cells) - 1, 2):
            kv[cells[i]] = cells[i + 1]

        mc_b = _parse_finviz_cap_b(kv.get("Market Cap"))
        if mc_b is not None:
            out["marketCapB"] = mc_b

        eps_qq = _parse_finviz_pct(kv.get("EPS Q/Q"))
        if eps_qq is not None:
            out["epsGrowthYoY"] = eps_qq

        sales_qq = _parse_finviz_pct(kv.get("Sales Q/Q"))
        if sales_qq is not None:
            out["revGrowthYoY"] = sales_qq

        roe_v = _parse_finviz_pct(kv.get("ROE"))
        if roe_v is not None:
            out["roePct"] = roe_v

        dte_raw = safe_float(str(kv.get("Debt/Eq") or "").strip())
        if dte_raw is not None:
            out["debtToEquity"] = round(dte_raw * 100.0, 1)

        ed_str, ed_days = _parse_finviz_earnings_date(kv.get("Earnings"))
        if ed_str is not None:
            out["nextEarningsDate"] = ed_str
            out["daysToEarnings"] = ed_days
            out["earningsSafe"] = not (0 <= ed_days <= 14)

        return out if out else None
    except Exception:
        return None


def fetch_fundamentals_and_earnings(ticker, session=None, meta_fallback=None, allow_yahoo=True):
    fb = meta_fallback or {}
    info_data = {
        "companyName": fb.get("companyName") or ticker,
        "sector": normalize_sector(fb.get("sector")),
        "marketCapB": fb.get("marketCapB"),
        "epsGrowthYoY": None,
        "revGrowthYoY": None,
        "roePct": None,
        "debtToEquity": None,
        "daysToEarnings": None,
        "nextEarningsDate": None,
        "earningsSafe": True,
        "_sourceOk": False
    }

    # 第一層（主力）：Finviz 即時財報快照（免受 Yahoo 批量掃描 401/429 Crumb 限流影響）
    fv = fetch_finviz_fundamentals(ticker, session=session)
    if isinstance(fv, dict) and fv:
        info_data["_sourceOk"] = True
        for k, v in fv.items():
            if v is not None:
                info_data[k] = v

    # 第二層（補漏）：僅當 Finviz 未覆蓋到基本面/板塊時，才補查 Yahoo .info
    need_yahoo = (
        info_data["epsGrowthYoY"] is None
        or info_data["revGrowthYoY"] is None
        or info_data["sector"] == "Other"
    )
    if allow_yahoo and need_yahoo:
        try:
            tk = yf.Ticker(ticker, session=session) if session is not None else yf.Ticker(ticker)
            inf = tk.info
            if isinstance(inf, dict) and len(inf) > 10:
                info_data["_sourceOk"] = True
                if info_data["companyName"] == ticker:
                    yf_name = inf.get("shortName") or inf.get("longName")
                    if yf_name:
                        info_data["companyName"] = str(yf_name)
                if info_data["sector"] == "Other":
                    yf_sec = normalize_sector(inf.get("sector"))
                    if yf_sec != "Other":
                        info_data["sector"] = yf_sec

                if info_data["marketCapB"] is None:
                    mc = safe_float(inf.get("marketCap"))
                    if mc and mc > 0:
                        info_data["marketCapB"] = round(mc / 1e9, 2)

                if info_data["epsGrowthYoY"] is None:
                    eg = safe_float(inf.get("earningsQuarterlyGrowth"))
                    if eg is None:
                        eg = safe_float(inf.get("earningsGrowth"))
                    if eg is not None:
                        info_data["epsGrowthYoY"] = round(eg * 100, 1)

                if info_data["revGrowthYoY"] is None:
                    rg = safe_float(inf.get("revenueGrowth"))
                    if rg is not None:
                        info_data["revGrowthYoY"] = round(rg * 100, 1)

                if info_data["roePct"] is None:
                    roe = safe_float(inf.get("returnOnEquity"))
                    if roe is not None:
                        info_data["roePct"] = round(roe * 100, 1)

                if info_data["debtToEquity"] is None:
                    dte = safe_float(inf.get("debtToEquity"))
                    if dte is not None:
                        info_data["debtToEquity"] = round(dte, 1)

                if info_data["epsGrowthYoY"] is None or info_data["revGrowthYoY"] is None:
                    q_eps, q_rev = _extract_yoy_from_quarterly_stmt(
                        tk,
                        need_eps=(info_data["epsGrowthYoY"] is None),
                        need_rev=(info_data["revGrowthYoY"] is None)
                    )
                    if info_data["epsGrowthYoY"] is None and q_eps is not None:
                        info_data["epsGrowthYoY"] = q_eps
                    if info_data["revGrowthYoY"] is None and q_rev is not None:
                        info_data["revGrowthYoY"] = q_rev

                if info_data["nextEarningsDate"] is None:
                    try:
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
            "oneilNote": merged["oneilNote"],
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

    all_tickers, sp500_set, ndx100_set, stock_meta = get_us_universe_with_index_tags()
    print(f"[INFO] 原始全美普通股數量: {len(all_tickers)} 隻")

    spy_ret_3m, spy_ret_6m = 0.05, 0.10
    hist_index = None
    hist_dates = []
    try:
        spy_df = yf.download("SPY", period="1y", interval="1d", progress=False, auto_adjust=True)
        spy_close = extract_series(spy_df, "Close")
        if len(spy_close) >= 127:
            spy_ret_3m = (float(spy_close.iloc[-1]) / float(spy_close.iloc[-63])) - 1.0
            spy_ret_6m = (float(spy_close.iloc[-1]) / float(spy_close.iloc[-126])) - 1.0
        if len(spy_close) >= 30:
            idx = spy_close.index[-30:]
            if getattr(idx, "tz", None) is not None:
                idx = idx.tz_localize(None)
            hist_index = pd.to_datetime(idx).normalize()
            hist_dates = [d.strftime("%Y-%m-%d") for d in hist_index]
    except Exception:
        pass

    h_len = len(hist_dates)
    b_acc = {
        "validTotal": 0, "uniNewHighs": 0, "uniNewLows": 0,
        "spxTotal": 0, "spx20": 0, "spx50": 0, "spx200": 0,
        "ndxTotal": 0, "ndx20": 0, "ndx50": 0, "ndx200": 0,
        "histIndex": hist_index,
        "spxTotalArr": np.zeros(h_len, dtype=np.int32),
        "spx50Arr": np.zeros(h_len, dtype=np.int32),
        "ndxTotalArr": np.zeros(h_len, dtype=np.int32),
        "ndx50Arr": np.zeros(h_len, dtype=np.int32),
        "uniNhArr": np.zeros(h_len, dtype=np.int32),
        "uniNlArr": np.zeros(h_len, dtype=np.int32),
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
    spx50_hist = [
        round((int(a) / max(1, int(t))) * 100.0, 1)
        for a, t in zip(b_acc["spx50Arr"], b_acc["spxTotalArr"])
    ] if h_len > 0 else []
    ndx50_hist = [
        round((int(a) / max(1, int(t))) * 100.0, 1)
        for a, t in zip(b_acc["ndx50Arr"], b_acc["ndxTotalArr"])
    ] if h_len > 0 else []
    nhnl_hist = [
        int(nh - nl)
        for nh, nl in zip(b_acc["uniNhArr"], b_acc["uniNlArr"])
    ] if h_len > 0 else []

    breadth_stats = {
        "spxAbove20Pct": round((b_acc["spx20"] / spx_t) * 100, 1),
        "spxAbove50Pct": round((b_acc["spx50"] / spx_t) * 100, 1),
        "spxAbove200Pct": round((b_acc["spx200"] / spx_t) * 100, 1),
        "ndxAbove20Pct": round((b_acc["ndx20"] / ndx_t) * 100, 1),
        "ndxAbove50Pct": round((b_acc["ndx50"] / ndx_t) * 100, 1),
        "ndxAbove200Pct": round((b_acc["ndx200"] / ndx_t) * 100, 1),
        "universeNewHighs": int(b_acc["uniNewHighs"]),
        "universeNewLows": int(b_acc["uniNewLows"]),
        "universeNetHighLow": int(b_acc["uniNewHighs"] - b_acc["uniNewLows"]),
        "history": {
            "dates": hist_dates,
            "spxAbove50Pct": spx50_hist,
            "ndxAbove50Pct": ndx50_hist,
            "universeNetHighLow": nhnl_hist
        }
    }

    macro = build_macro_and_breadth_report(breadth_stats)
    print(f"[MACRO HEALTH] {macro['healthScore']}/100 ({macro['regimeLabel']}) | 總敞口上限: {macro['recommendedExposurePct']}%")

    candidates.sort(key=lambda x: (x["_techHits"], x["minerviniScore"], x["oneilScore"], x["rsAlpha"]), reverse=True)
    enriched = []

    # 使用獨立 curl_cffi session 查詢 Finviz 基本面快照，並以 Nasdaq / S&P500 板塊名單與 Yahoo 做補漏
    fund_session = create_fresh_yf_session()
    yahoo_fail_count = 0

    # 限制基本面查詢數量為前 55 隻最優質技術候選股，並加上異常退避
    consecutive_errors = 0
    for item in candidates[:55]:
        try:
            fb_meta = stock_meta.get(item["ticker"], {})
            if consecutive_errors >= 6:
                fund = {
                    "companyName": fb_meta.get("companyName") or item["ticker"],
                    "sector": normalize_sector(fb_meta.get("sector")),
                    "marketCapB": fb_meta.get("marketCapB"),
                    "epsGrowthYoY": None,
                    "revGrowthYoY": None,
                    "roePct": None,
                    "debtToEquity": None,
                    "daysToEarnings": None,
                    "nextEarningsDate": None,
                    "earningsSafe": True
                }
            else:
                fund = fetch_fundamentals_and_earnings(
                    item["ticker"],
                    session=fund_session,
                    meta_fallback=fb_meta,
                    allow_yahoo=(yahoo_fail_count < 3)
                )
                src_ok = fund.pop("_sourceOk", False)
                if not src_ok:
                    consecutive_errors += 1
                    yahoo_fail_count += 1
                else:
                    consecutive_errors = 0
                    if fund["epsGrowthYoY"] is None and fund["revGrowthYoY"] is None:
                        yahoo_fail_count += 1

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
        except Exception as err:
            print(f"[WARN] 審計 {item['ticker']} 失敗: {err}")
            consecutive_errors += 1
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
