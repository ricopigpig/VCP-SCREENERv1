import csv
import io
import json
import math
import os
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timedelta, timezone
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

# Long-candidate universe floor (US$ billions). Override with env VCP_MIN_MCAP_B (e.g. "5" for ~Russell 1000).
MIN_MARKET_CAP_B = float(os.environ.get("VCP_MIN_MCAP_B", "2.0"))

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
            ind = str(r.get("industry") or "").strip()
            meta[sym] = {
                "companyName": name,
                "sector": sec,
                "industry": ind,
                "marketCapB": mc_b
            }
        print(f"[INFO] 已載入 Nasdaq 全美股票板塊/市值對照表: {len(meta)} 隻")
    except Exception as e:
        print(f"[WARN] Nasdaq 板塊名單暫不可用: {e}")
    return meta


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
    cosd = (datetime.now(timezone.utc) - timedelta(days=200)).strftime("%Y-%m-%d")
    for attempt in range(2):
        try:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={cosd}"
            raw = http_get_text(url, headers=headers, timeout=16)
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
            time.sleep(0.8 * (attempt + 1))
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


def analyze_index_distribution_and_ftd(idx_df):
    """QTS Ch 12 & O'Neil: Distribution Days (15d/25d + exact dates & roll-off) + Churning + Follow-Through Day (FTD) State Machine"""
    res = {
        "lastClose": None,
        "lastRetPct": 0.0,
        "ema21": None,
        "sma50": None,
        "sma200": None,
        "above21": False,
        "above50": False,
        "sma50Up": False,
        "above200": False,
        "dd15": 0,
        "dd25": 0,
        "churn25": 0,
        "ddRiskLevel": "LOW",
        "ddList": [],
        "drawdownFromPeakPct": 0.0,
        "ftdStatus": "NO_CORRECTION",
        "ftdLabel": "未進入回調",
        "rallyDay": 0,
        "ftdDate": None,
        "ftdGainPct": None,
        "ftdLow": None,
        "distToFtdLowPct": None,
        "postFtdDd3": 0,
        "postFtdDd": 0,
        "ema10": None,
        "ema10Below21": False,
        "deathCross": False,
        "imminentDeathCross": False,
        "goldenCrossRecent": False,
        "maCrossDate": None,
        "ma50Vs200Pct": None,
        "extAbove50Pct": None,
        "taSignals": []
    }
    if idx_df is None or idx_df.empty:
        return res
    try:
        c = extract_series(idx_df, "Close")
        h = extract_series(idx_df, "High")
        l = extract_series(idx_df, "Low")
        v = extract_series(idx_df, "Volume")
        al = pd.concat([c.rename("c"), h.rename("h"), l.rename("l"), v.rename("v")], axis=1).dropna()
        if len(al) < 60:
            return res

        al["ema10"] = al["c"].ewm(span=10, adjust=False).mean()
        al["ema21"] = al["c"].ewm(span=21, adjust=False).mean()
        al["sma50"] = al["c"].rolling(50).mean()
        al["sma200"] = al["c"].rolling(200).mean()
        al["vol50"] = al["v"].rolling(50).mean()
        al["ret"] = al["c"].pct_change()
        al["h20"] = al["h"].rolling(20).max()

        last_c = float(al["c"].iloc[-1])
        res["lastClose"] = round(last_c, 2)
        res["lastRetPct"] = round(safe_float(al["ret"].iloc[-1], 0.0) * 100.0, 2)
        res["ema10"] = round(float(al["ema10"].iloc[-1]), 2)
        res["ema21"] = round(float(al["ema21"].iloc[-1]), 2)
        res["sma50"] = round(float(al["sma50"].iloc[-1]), 2)
        res["above21"] = bool(last_c > al["ema21"].iloc[-1])
        res["above50"] = bool(last_c > al["sma50"].iloc[-1])
        res["sma50Up"] = bool(al["sma50"].iloc[-1] > al["sma50"].iloc[-6])
        res["ema10Below21"] = bool(al["ema10"].iloc[-1] < al["ema21"].iloc[-1])
        res["extAbove50Pct"] = round(((last_c / float(al["sma50"].iloc[-1])) - 1.0) * 100.0, 2) if float(al["sma50"].iloc[-1]) > 0 else None

        ta_sigs = []
        if pd.notna(al["sma200"].iloc[-1]):
            s50_now = float(al["sma50"].iloc[-1])
            s200_now = float(al["sma200"].iloc[-1])
            res["sma200"] = round(s200_now, 2)
            res["above200"] = bool(last_c > s200_now)
            ma_gap_pct = round(((s50_now / s200_now) - 1.0) * 100.0, 2) if s200_now > 0 else 0.0
            res["ma50Vs200Pct"] = ma_gap_pct
            res["deathCross"] = bool(s50_now < s200_now)
            res["imminentDeathCross"] = bool((not res["deathCross"]) and (ma_gap_pct <= 2.0) and (not res["sma50Up"]))

            # Detect exact recent Death Cross / Golden Cross date in last 40 trading days
            valid_ma = al[["sma50", "sma200"]].dropna().tail(45)
            for k in range(len(valid_ma) - 1, 0, -1):
                p50, p200 = float(valid_ma["sma50"].iloc[k - 1]), float(valid_ma["sma200"].iloc[k - 1])
                c50, c200 = float(valid_ma["sma50"].iloc[k]), float(valid_ma["sma200"].iloc[k])
                if res["deathCross"] and p50 >= p200 and c50 < c200:
                    res["maCrossDate"] = pd.to_datetime(valid_ma.index[k]).strftime("%Y-%m-%d")
                    break
                if (not res["deathCross"]) and p50 <= p200 and c50 > c200:
                    res["maCrossDate"] = pd.to_datetime(valid_ma.index[k]).strftime("%Y-%m-%d")
                    if (len(valid_ma) - 1 - k) <= 15:
                        res["goldenCrossRecent"] = True
                    break

            if res["deathCross"]:
                dt_note = f"（{res['maCrossDate']} 觸發）" if res["maCrossDate"] else ""
                ta_sigs.append({"level": "critical", "tag": "💀 死亡交叉", "text": f"50MA (${res['sma50']}) < 200MA (${res['sma200']}){dt_note}，中長線進入空頭結構！"})
            elif res["imminentDeathCross"]:
                ta_sigs.append({"level": "warning", "tag": "⚠️ 瀕臨死亡交叉", "text": f"50MA 向下逼近 200MA（僅距 +{ma_gap_pct}%），一旦跌穿將形成死亡交叉！"})
            elif res["goldenCrossRecent"]:
                ta_sigs.append({"level": "bull", "tag": "✨ 黃金交叉", "text": f"50MA 於 {res['maCrossDate']} 上穿 200MA，中長線轉強確認！"})
            if not res["above200"]:
                ta_sigs.append({"level": "critical", "tag": "🚨 跌穿 200MA", "text": f"收盤 ${res['lastClose']} 低於 200MA (${res['sma200']}) 長期牛熊線！"})

        if not res["above50"]:
            ta_sigs.append({"level": "warning", "tag": "⚠️ 跌穿 50MA", "text": f"收盤 ${res['lastClose']} 低於 50MA (${res['sma50']}) 機構生命線"})
        if res["ema10Below21"]:
            ta_sigs.append({"level": "warning", "tag": "📉 10/21E 短線死叉", "text": f"10EMA (${res['ema10']}) < 21EMA (${res['ema21']})，短線動能轉弱"})
        elif res["extAbove50Pct"] is not None and res["extAbove50Pct"] >= 7.0:
            ta_sigs.append({"level": "warning", "tag": "🔥 乖離偏大", "text": f"現價高於 50MA +{res['extAbove50Pct']}%，短線慎防獲利回吐"})
        res["taSignals"] = ta_sigs

        # Rolling Distribution Days (close <= -0.2% & vol > prev_vol, expire after 25 trading days or +5% rally above DD close)
        n = len(al)
        dd_indices = []
        churn_indices = []
        dd_records = []
        for i in range(max(1, n - 25), n):
            ret_i = safe_float(al["ret"].iloc[i], 0.0)
            vol_i = safe_float(al["v"].iloc[i], 0.0)
            vol_prev = safe_float(al["v"].iloc[i - 1], 0.0)
            c_i = safe_float(al["c"].iloc[i], 0.0)
            h_i = safe_float(al["h"].iloc[i], 0.0)
            h20_i = safe_float(al["h20"].iloc[i], h_i)
            v50_i = safe_float(al["vol50"].iloc[i], vol_i)

            future_max = safe_float(al["c"].iloc[i:].max(), c_i)
            if c_i > 0 and future_max >= c_i * 1.05:
                continue  # O'Neil +5% rally expiration

            is_dd = (ret_i <= -0.002) and (vol_i > vol_prev)
            is_churn = (v50_i > 0 and vol_i > v50_i * 1.20) and (abs(ret_i) < 0.0025) and (h_i >= h20_i * 0.99)
            if is_dd or is_churn:
                dd_indices.append(i)
                if is_churn and not is_dd:
                    churn_indices.append(i)
                dt_str = pd.to_datetime(al.index[i]).strftime("%m/%d")
                days_ago = (n - 1) - i
                days_left = max(1, 25 - days_ago)
                dd_records.append({
                    "date": dt_str,
                    "retPct": round(ret_i * 100.0, 2),
                    "isChurn": bool(is_churn and not is_dd),
                    "daysLeft": int(days_left)
                })

        res["dd25"] = len(dd_indices)
        res["dd15"] = sum(1 for idx in dd_indices if idx >= n - 15)
        res["churn25"] = len(churn_indices)
        res["ddList"] = list(reversed(dd_records))  # newest first
        res["ddRiskLevel"] = "HIGH" if (res["dd25"] >= 6 or res["dd15"] >= 5) else ("ELEVATED" if (res["dd25"] >= 4 or res["dd15"] >= 3) else "LOW")

        # Follow-Through Day (FTD) State Machine over last 90 trading days
        win = al.tail(90).reset_index()
        date_col = win.columns[0]
        peak_pos = int(win["h"].idxmax())
        peak_high = float(win["h"].iloc[peak_pos])
        cur_close = float(win["c"].iloc[-1])
        post_peak = win.iloc[peak_pos:]
        trough_pos = int(post_peak["l"].idxmin())
        trough_low = float(win["l"].iloc[trough_pos])
        max_dd_pct = ((trough_low / peak_high) - 1.0) * 100.0 if peak_high > 0 else 0.0
        cur_dd_pct = ((cur_close / peak_high) - 1.0) * 100.0 if peak_high > 0 else 0.0
        res["drawdownFromPeakPct"] = round(cur_dd_pct, 2)

        if max_dd_pct <= -5.0 and trough_pos > peak_pos:
            # Determine Day 1
            t_h = float(win["h"].iloc[trough_pos])
            t_l = float(win["l"].iloc[trough_pos])
            t_c = float(win["c"].iloc[trough_pos])
            t_cr = (t_c - t_l) / (t_h - t_l) if t_h > t_l else 0.5
            day1_pos = None
            if t_cr > 0.50:
                day1_pos = trough_pos
            else:
                for k in range(trough_pos + 1, len(win)):
                    if float(win["c"].iloc[k]) > float(win["c"].iloc[k - 1]):
                        day1_pos = k
                        break

            if day1_pos is None:
                res["ftdStatus"] = "IN_CORRECTION"
                res["ftdLabel"] = f"🔴 調整尋底中 ({round(cur_dd_pct, 1)}%)"
            else:
                swing_low = trough_low
                rally_day = 0
                ftd_pos = None
                for k in range(day1_pos, len(win)):
                    if float(win["c"].iloc[k]) < swing_low:
                        rally_day = 0
                        ftd_pos = None
                        swing_low = min(swing_low, float(win["l"].iloc[k]))
                        continue
                    rally_day += 1
                    ret_k = safe_float(win["ret"].iloc[k], 0.0)
                    v_k = safe_float(win["v"].iloc[k], 0.0)
                    v_p = safe_float(win["v"].iloc[k - 1], 0.0) if k > 0 else v_k
                    if ftd_pos is None and rally_day >= 4 and ret_k >= 0.0125 and v_k > v_p:
                        ftd_pos = k

                res["rallyDay"] = rally_day
                if ftd_pos is not None:
                    ftd_low = float(win["l"].iloc[ftd_pos])
                    ftd_dt = pd.to_datetime(win[date_col].iloc[ftd_pos]).strftime("%Y-%m-%d")
                    ftd_gain = round(safe_float(win["ret"].iloc[ftd_pos], 0.0) * 100.0, 2)
                    post_ftd = win.iloc[ftd_pos + 1:]
                    broke_ftd_low = any(float(x) < ftd_low for x in post_ftd["c"])
                    post_dd3 = 0
                    post_dd = 0
                    for m_i in range(ftd_pos + 1, min(len(win), ftd_pos + 11)):
                        if safe_float(win["ret"].iloc[m_i], 0.0) <= -0.002 and safe_float(win["v"].iloc[m_i], 0.0) > safe_float(win["v"].iloc[m_i - 1], 0.0):
                            post_dd += 1
                            if m_i <= ftd_pos + 3:
                                post_dd3 += 1
                    res["ftdDate"] = ftd_dt
                    res["ftdGainPct"] = ftd_gain
                    res["ftdLow"] = round(ftd_low, 2)
                    res["distToFtdLowPct"] = round(((cur_close / ftd_low) - 1.0) * 100.0, 2) if ftd_low > 0 else None
                    res["postFtdDd3"] = post_dd3
                    res["postFtdDd"] = post_dd
                    if broke_ftd_low:
                        res["ftdStatus"] = "FTD_FAILED"
                        res["ftdLabel"] = f"🔴 FTD 失效 (跌穿 {ftd_dt} 低點 ${round(ftd_low, 2)})"
                    elif post_dd3 >= 1 or post_dd >= 2:
                        res["ftdStatus"] = "FTD_VULNERABLE"
                        res["ftdLabel"] = f"🟡 FTD 脆弱 ({ftd_dt} +{ftd_gain}%，FTD 後出現 {post_dd} 出貨日)"
                    else:
                        res["ftdStatus"] = "FTD_CONFIRMED"
                        res["ftdLabel"] = f"🟢 FTD 確認 ({ftd_dt} +{ftd_gain}% | 守位 ${round(ftd_low, 2)})"
                elif rally_day > 0:
                    res["ftdStatus"] = "RALLY_ATTEMPT"
                    res["ftdLabel"] = f"🟡 反彈嘗試 Day {rally_day} (待 Day 4+ 放量 ≥+1.25% FTD)"
                else:
                    res["ftdStatus"] = "IN_CORRECTION"
                    res["ftdLabel"] = f"🔴 調整尋底中 ({round(cur_dd_pct, 1)}%)"
        else:
            res["ftdStatus"] = "NO_CORRECTION"
            res["ftdLabel"] = f"🟢 上升趨勢非回調期 (距90日高 {round(cur_dd_pct, 1)}%)"
    except Exception:
        pass
    return res


def build_macro_and_breadth_report(breadth_stats, etf_rotation, env_stats=None):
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
    spx_idx_info = analyze_index_distribution_and_ftd(None)
    qqq_idx_info = analyze_index_distribution_and_ftd(None)

    try:
        m_df = yf.download(["SPY", "QQQ", "RSP", "SPHB", "SPLV", "HYG", "IEF", "^VIX", "^VIX3M"], period="1y", interval="1d", group_by="ticker", progress=False, auto_adjust=True)
        spy_df = extract_ticker_df(m_df, "SPY", False)
        qqq_df = extract_ticker_df(m_df, "QQQ", False)
        spx_idx_info = analyze_index_distribution_and_ftd(spy_df)
        qqq_idx_info = analyze_index_distribution_and_ftd(qqq_df)

        spy_c = extract_series(spy_df, "Close")
        qqq_c = extract_series(qqq_df, "Close")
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

    # STRICT DATA HONESTY: Never fabricate/imply FRED credit spreads or CNN Fear & Greed if upstream fails!
    fred_available = (hy_oas is not None)
    ccc_available = (ccc_oas is not None)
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
    fg_available = (fg_score is not None)
    b_hist = breadth_stats.get("history", {})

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
        vix_status = "unavailable"

    fg_status = ("green" if 55 <= fg_score <= 75 else ("red" if fg_score < 35 else "yellow")) if fg_available else "unavailable"
    hy_status = ("green" if hy_oas < 3.5 else ("red" if hy_oas > 4.5 else "yellow")) if fred_available else "unavailable"
    ccc_status = ("green" if ccc_oas < 7.0 else ("red" if ccc_oas > 8.0 else "yellow")) if ccc_available else "unavailable"
    ccc_aaa_status = ("green" if ccc_aaa_spread < 6.5 else ("red" if ccc_aaa_spread > 8.0 else "yellow")) if ccc_aaa_spread is not None else "unavailable"
    rsp_final_status = rsp_spy_light if rsp_spy_ratio is not None else "unavailable"
    sphb_final_status = sphb_splv_light if sphb_splv_ratio is not None else "unavailable"

    def safe_status_lbl(st):
        return "⚠️ 無法取得" if st == "unavailable" else status_label_for(st)

    mkt_date = (vix_dates[-1] if vix_dates else (rsp_dates[-1] if rsp_dates else (b_dates[-1] if b_dates else None)))

    indicators = {
        "spxBreadth": {
            "status": spx_status, "statusLabel": safe_status_lbl(spx_status), "available": bool(b_dates),
            "asOfDate": b_dates[-1] if b_dates else None, "source": "Yahoo 全美股掃描",
            "current": spx50_cur, "unit": "%", "higherIsBetter": True,
            "chg1W": spx_1w, "chg1M": spx_1m, "chgUnit": "pp",
            "dates": b_dates, "values": spx50_hist, "refLine": 60.0, "refLabel": "牛市線 60%"
        },
        "ndxBreadth": {
            "status": ndx_status, "statusLabel": safe_status_lbl(ndx_status), "available": bool(b_dates),
            "asOfDate": b_dates[-1] if b_dates else None, "source": "Yahoo 全美股掃描",
            "current": ndx50_cur, "unit": "%", "higherIsBetter": True,
            "chg1W": ndx_1w, "chg1M": ndx_1m, "chgUnit": "pp",
            "dates": b_dates, "values": ndx50_hist, "refLine": 60.0, "refLabel": "牛市線 60%"
        },
        "netNhNl": {
            "status": nhnl_status, "statusLabel": safe_status_lbl(nhnl_status), "available": bool(b_dates),
            "asOfDate": b_dates[-1] if b_dates else None, "source": "Yahoo 全美股掃描",
            "current": net_nh_nl, "unit": "", "higherIsBetter": True,
            "chg1W": int(nhnl_1w) if nhnl_1w is not None else None,
            "chg1M": int(nhnl_1m) if nhnl_1m is not None else None,
            "chgUnit": "",
            "dates": b_dates, "values": nhnl_hist, "refLine": 0.0, "refLabel": "零軸 0"
        },
        "vixTerm": {
            "status": vix_status, "statusLabel": safe_status_lbl(vix_status), "available": vix_val is not None,
            "asOfDate": vix_dates[-1] if vix_dates else None, "source": "Yahoo ^VIX / ^VIX3M",
            "unavailableReason": None if vix_val is not None else "無法拉取 ^VIX / ^VIX3M 報價",
            "current": vix_term_ratio, "unit": "", "higherIsBetter": False,
            "chg1W": vix_ratio_1w, "chg1M": vix_ratio_1m, "chgUnit": "",
            "vixChg1W": vix_1w, "vixChg1M": vix_1m,
            "dates": vix_dates, "values": vix_ratio_vals, "refLine": 1.0, "refLabel": "倒掛警線 1.0"
        },
        "fearGreed": {
            "status": fg_status, "statusLabel": safe_status_lbl(fg_status), "available": fg_available,
            "asOfDate": fg_dates[-1] if fg_dates else None, "source": "CNN Fear & Greed API",
            "unavailableReason": None if fg_available else "CNN API 無法連線或限流（絕不推算假數）",
            "current": fg_score, "unit": "", "higherIsBetter": True,
            "chg1W": fg_1w, "chg1M": fg_1m, "chgUnit": "pt",
            "dates": fg_dates, "values": fg_vals, "refLine": 50.0, "refLabel": "中性線 50"
        },
        "hyOas": {
            "status": hy_status, "statusLabel": safe_status_lbl(hy_status), "available": fred_available,
            "asOfDate": fred_date if fred_available else None, "source": "FRED ICE BofA (T-1 官方發布)",
            "unavailableReason": None if fred_available else "FRED API 無法連線（絕不推算假數）",
            "current": hy_oas, "unit": "%", "higherIsBetter": False,
            "chg1W": hy_chg_1w, "chg1M": hy_chg_1m, "chgUnit": "pp",
            "dates": hy_dates, "values": hy_vals, "refLine": 4.5, "refLabel": "緊縮線 4.5%"
        },
        "creditGrades": {
            "status": ccc_status, "statusLabel": safe_status_lbl(ccc_status), "available": ccc_available,
            "asOfDate": ccc_dates[-1] if ccc_dates else None, "source": "FRED ICE BofA (T-1 官方發布)",
            "unavailableReason": None if ccc_available else "FRED CCC/BBB/AAA 無法連線",
            "current": ccc_oas, "unit": "%", "higherIsBetter": False,
            "chg1W": ccc_chg_1w, "chg1M": ccc_chg_1m, "chgUnit": "pp",
            "dates": ccc_dates, "values": ccc_vals, "refLine": 8.0, "refLabel": "CCC 警線 8.0%"
        },
        "cccAaa": {
            "status": ccc_aaa_status, "statusLabel": safe_status_lbl(ccc_aaa_status), "available": ccc_aaa_spread is not None,
            "asOfDate": ccc_aaa_dates[-1] if ccc_aaa_dates else None, "source": "FRED CCC − AAA",
            "unavailableReason": None if ccc_aaa_spread is not None else "FRED 信用數據無法連線",
            "current": ccc_aaa_spread, "unit": "%", "higherIsBetter": False,
            "chg1W": ccc_aaa_1w, "chg1M": ccc_aaa_1m, "chgUnit": "pp",
            "dates": ccc_aaa_dates, "values": ccc_aaa_vals, "refLine": 8.0, "refLabel": "違約警線 8.0%"
        },
        "rspSpy": {
            "status": rsp_final_status, "statusLabel": safe_status_lbl(rsp_final_status), "available": rsp_spy_ratio is not None,
            "asOfDate": rsp_dates[-1] if rsp_dates else None, "source": "Yahoo RSP / SPY",
            "unavailableReason": None if rsp_spy_ratio is not None else "無法拉取 RSP/SPY 報價",
            "current": rsp_spy_ratio, "unit": "", "higherIsBetter": True,
            "chg1W": rsp_1w, "chg1M": rsp_1m, "chgUnit": "%",
            "dates": rsp_dates, "values": rsp_vals, "ma20": rsp_ma20_vals,
            "refLine": rsp_spy_ma20, "refLabel": "20MA"
        },
        "sphbSplv": {
            "status": sphb_final_status, "statusLabel": safe_status_lbl(sphb_final_status), "available": sphb_splv_ratio is not None,
            "asOfDate": sphb_dates[-1] if sphb_dates else None, "source": "Yahoo SPHB / SPLV",
            "unavailableReason": None if sphb_splv_ratio is not None else "無法拉取 SPHB/SPLV 報價",
            "current": sphb_splv_ratio, "unit": "", "higherIsBetter": True,
            "chg1W": sphb_1w, "chg1M": sphb_1m, "chgUnit": "%",
            "dates": sphb_dates, "values": sphb_vals, "ma20": sphb_ma20_vals,
            "refLine": sphb_splv_ma20, "refLabel": "20MA"
        }
    }

    unavailable_items = [
        {"key": k, "source": v.get("source"), "reason": v.get("unavailableReason") or "數據無法取得"}
        for k, v in indicators.items() if not v.get("available", True)
    ]
    fred_any_date = fred_date or (ccc_dates[-1] if ccc_dates else None)
    data_integrity = {
        "marketDataDate": mkt_date,
        "fredDate": fred_any_date,
        "fearGreedDate": fg_dates[-1] if fg_dates else None,
        "allCoreAvailable": len(unavailable_items) == 0,
        "unavailableCount": len(unavailable_items),
        "unavailableItems": unavailable_items
    }

    status_summary = {
        "green": sum(1 for v in indicators.values() if v["status"] == "green"),
        "yellow": sum(1 for v in indicators.values() if v["status"] == "yellow"),
        "red": sum(1 for v in indicators.values() if v["status"] == "red"),
        "unavailable": sum(1 for v in indicators.values() if v["status"] == "unavailable")
    }

    # ==================== 官方 QT 操盤燈號 (4–12 分) ====================
    # 1. Index Trend (1/2/3)
    max_dd15 = max(spx_idx_info["dd15"], qqq_idx_info["dd15"])
    max_dd25 = max(spx_idx_info["dd25"], qqq_idx_info["dd25"])
    if (not spx_idx_info["above50"] and not spx_idx_info["sma50Up"]) or (not qqq_idx_info["above50"] and not qqq_idx_info["sma50Up"]) or max_dd15 >= 5 or max_dd25 >= 6:
        idx_trend_score = 1
    elif spx_idx_info["above50"] and spx_idx_info["sma50Up"] and qqq_idx_info["above50"] and qqq_idx_info["sma50Up"] and max_dd15 <= 3 and max_dd25 <= 4:
        idx_trend_score = 3
    else:
        idx_trend_score = 2

    # 2. Breadth vs MA10 (1/2/3)
    spx_ma10 = float(np.mean(spx50_hist[-10:])) if len(spx50_hist) >= 10 else spx50_cur
    nhnl_ma10 = float(np.mean(nhnl_hist[-10:])) if len(nhnl_hist) >= 10 else net_nh_nl
    if spx50_cur > 50.0 and spx50_cur >= spx_ma10 and net_nh_nl > 0 and net_nh_nl >= nhnl_ma10:
        breadth_score = 3
    elif spx50_cur < 50.0 and spx50_cur <= spx_ma10 and net_nh_nl < 0:
        breadth_score = 1
    else:
        breadth_score = 2

    # 3. Exit / Crisis (VIX + HY OAS vs MA10) (1/2/3)
    hy_ma10 = float(np.mean(hy_vals[-10:])) if len(hy_vals) >= 10 else (hy_oas or 3.5)
    if (vix_val is not None and vix_val > 30.0) or (hy_oas is not None and hy_oas > 5.0):
        exit_score = 1
    elif (vix_val is not None and vix_val >= 26.0) or (hy_oas is not None and hy_oas >= 4.0 and hy_oas >= hy_ma10):
        exit_score = 2
    else:
        exit_score = 3

    # 4. Trading Environment Proxy (1=Hard Penny, 2=Neutral, 3=Easy Dollar)
    ev = env_stats or {}
    long_ready = ev.get("longCandidateCount", 0)
    mvp_cnt = ev.get("mvpCount", 0)
    if spx50_cur < 35.0 or (long_ready < 40 and mvp_cnt < 5):
        env_score = 1
        env_label = "🔴 困難 (Hard Penny)"
    elif spx50_cur >= 60.0 and long_ready >= 120 and mvp_cnt >= 15:
        env_score = 3
        env_label = "🟢 容易 (Easy Dollar)"
    else:
        env_score = 2
        env_label = "🟡 中性 (Neutral)"

    qt_total = idx_trend_score + breadth_score + exit_score + env_score
    if qt_total <= 6 or (not spx_idx_info["above50"] and not qqq_idx_info["above50"] and max_dd25 >= 5):
        qt_light, qt_label, cash_range, sdd_cap = "RED", "🔴 紅燈防守 (Conservative)", "50%–100% 現金", "-1% 至 -2% SDD"
    elif qt_total >= 11 or (qt_total == 10 and env_score == 3):
        qt_light, qt_label, cash_range, sdd_cap = "GREEN", "🟢 綠燈進攻 (Aggressive)", "0%–25% 現金（預設無槓桿）", "-3% 至 -5% SDD"
    else:
        qt_light, qt_label, cash_range, sdd_cap = "YELLOW", "🟡 黃燈嘗試 (Trial / Profit-Funded)", "25%–50% 現金", "-2% 至 -3% SDD"

    defensive_leading = [
        e["ticker"] for e in (etf_rotation or [])
        if e["ticker"] in ("XLV", "XLU", "XLP") and e["quadrant"] == "Leading"
    ]

    qt_light_obj = {
        "light": qt_light,
        "label": qt_label,
        "totalScore": qt_total,
        "maxScore": 12,
        "envScore": env_score,
        "envLabel": env_label,
        "indexTrendScore": idx_trend_score,
        "breadthScore": breadth_score,
        "exitScore": exit_score,
        "cashRange": cash_range,
        "sddCapRange": sdd_cap,
        "spxDd15": spx_idx_info["dd15"],
        "spxDd25": spx_idx_info["dd25"],
        "qqqDd15": qqq_idx_info["dd15"],
        "qqqDd25": qqq_idx_info["dd25"],
        "spxFtd": spx_idx_info,
        "qqqFtd": qqq_idx_info,
        "defensiveLeading": defensive_leading,
        "defensiveAlert": len(defensive_leading) >= 2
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
    if max_dd25 >= 6:
        score -= 8
    elif max_dd25 >= 4:
        score -= 4

    health_score = int(round(max(5, min(100, score))))

    # ==================== DUAL-BENCHMARK (SP500 & NDX100) FTD + DISTRIBUTION DAY EXPOSURE ENGINE ====================
    spx_st = spx_idx_info["ftdStatus"]
    qqq_st = qqq_idx_info["ftdStatus"]
    spx_dd25, spx_dd15 = spx_idx_info["dd25"], spx_idx_info["dd15"]
    qqq_dd25, qqq_dd15 = qqq_idx_info["dd25"], qqq_idx_info["dd15"]
    dd_heavy = (spx_dd25 >= 6 or qqq_dd25 >= 6 or spx_dd15 >= 5 or qqq_dd15 >= 5)
    dd_elevated = (spx_dd25 >= 4 or qqq_dd25 >= 4 or spx_dd15 >= 3 or qqq_dd15 >= 3)
    both_ftd_ok = (spx_st in ("FTD_CONFIRMED", "NO_CORRECTION") and qqq_st in ("FTD_CONFIRMED", "NO_CORRECTION"))
    any_ftd_confirmed = (spx_st == "FTD_CONFIRMED" or qqq_st == "FTD_CONFIRMED")
    both_bear_no_ftd = (spx_st in ("IN_CORRECTION", "RALLY_ATTEMPT", "FTD_FAILED") and qqq_st in ("IN_CORRECTION", "RALLY_ATTEMPT", "FTD_FAILED"))
    any_ftd_failed = (spx_st == "FTD_FAILED" or qqq_st == "FTD_FAILED")

    if both_bear_no_ftd or any_ftd_failed:
        ftd_code = "CASH_WAIT_FTD"
        ftd_color = "red"
        ftd_badge = "🛑 紅燈防守（<50% 敞口 • 可啟動 Stage 3 領先空頭）"
        ftd_band = "0%–35%（紅燈 <50% • 現金泊 SGOV + 領先空頭對沖）"
        ftd_cap = 35
        ftd_summary = f"S&P 500 ({spx_idx_info['ftdLabel']}) • NASDAQ 100 ({qqq_idx_info['ftdLabel']})。紅燈環境多頭壓喺 <50%，並可按紀律啟動 ⚡ Stage 3 領先空頭對沖！"
    elif both_ftd_ok and not dd_elevated and spx_idx_info["above50"] and qqq_idx_info["above50"]:
        ftd_code = "SCALE_UP"
        ftd_color = "green"
        ftd_badge = "🚀 綠燈積極進攻（雙指數多頭 + 低派貨日 • 75%–100%）"
        ftd_band = "75%–100%（預設無槓桿；達 +1.5R 推保本釋放 SDD 後再加碼，嚴禁沽空）"
        ftd_cap = 100
        ftd_summary = f"S&P 500 (DD {spx_dd25}日) 與 NASDAQ 100 (DD {qqq_dd25}日) 雙雙站穩 50SMA 且派貨日健康（≤3日），屬 75%–100% 進攻窗口；達 +1.5R 即推保本釋放 SDD，+3R 用 10EMA -1.0%～-1.5% 緩衝追蹤！"
    elif any_ftd_confirmed and dd_heavy:
        ftd_code = "ENTER_FTD_CAUTIOUS"
        ftd_color = "yellow"
        ftd_badge = "⚡ 黃燈 FTD 試水溫（派貨日偏高 • 50%–65% • 黃燈禁空）"
        ftd_band = "50%–65%（黃燈精選龍頭，嚴禁主動空個股）"
        ftd_cap = 65
        ftd_summary = f"雙指數已見 FTD（SPY 守位 ${spx_idx_info['ftdLow'] or '—'} / QQQ 守位 ${qqq_idx_info['ftdLow'] or '—'}），但 25D 派貨日偏高（SPX {spx_dd25} 日 / QQQ {qqq_dd25} 日），黃燈倉位控制喺 50%–65% 且嚴禁主動做空！"
    elif dd_heavy:
        ftd_code = "REDUCE_DD"
        ftd_color = "orange"
        ftd_badge = "🟠 紅/橙派貨日超標警戒（<50% 敞口 • 鎖利防守）"
        ftd_band = "25%–45%（<50% 防守，推保本鎖利）"
        ftd_cap = 45
        ftd_summary = f"機構派貨日達高危水平（25D: SPX {spx_dd25} 日 / QQQ {qqq_dd25} 日；15D: SPX {spx_dd15} / QQQ {qqq_dd15}），將敞口壓回 <50%、達 +1.5R 持倉推保本，勿盲目追高。"
    elif any_ftd_confirmed:
        ftd_code = "ENTER_FTD"
        ftd_color = "green"
        ftd_badge = "🟢 FTD 確認進場訊號（75%–100% 逐步加碼）"
        ftd_band = "75%–100%（見 +1.5R 保本即滾動加碼，嚴禁沽空）"
        ftd_cap = 100
        ftd_summary = f"S&P 500 / NASDAQ 100 已觸發有效 FTD 且派貨日受控（SPX {spx_dd25} 日 / QQQ {qqq_dd25} 日），可佈局 75%–100% 領袖倉位，並以 FTD 低點作底線防守！"
    else:
        ftd_code = "HOLD_CAUTIOUS"
        ftd_color = "yellow"
        ftd_badge = "🟡 黃燈謹慎輪動（50%–75% 敞口 • 黃燈禁空）"
        ftd_band = "50%–75%（精選領袖 +1.5R 推保本，嚴禁主動做空）"
        ftd_cap = 75
        ftd_summary = f"S&P 500 (DD {spx_dd25}日) / NASDAQ 100 (DD {qqq_dd25}日) 處於黃燈輪動期，多頭維持 50%–75%（+1.5R 推保本釋放 SDD），2026 回測實證黃燈切勿主動沽空！"

    ftd_exposure_signal = {
        "actionCode": ftd_code,
        "actionColor": ftd_color,
        "actionBadge": ftd_badge,
        "suggestedExposureBand": ftd_band,
        "suggestedExposurePct": ftd_cap,
        "summary": ftd_summary
    }

    if health_score >= 78 and qt_light == "GREEN":
        regime, regime_label, exp_cap, sizing = "STRONG_BULL", "🟢 強勢綠燈 (75%–100%)", 100, "FP (1.0–1.25%) • SDD 上限 -5% • 預設無槓桿"
        directive = f"✅【PM 綠燈進攻】Macro Health {health_score}/100 | QT 燈號 {qt_total}/12 ({qt_label})，倉位區間 75%–100%，達 +1.5R 推保本釋放 SDD 後逐步加碼！"
    elif health_score >= 60 or qt_light == "GREEN":
        regime, regime_label, exp_cap, sizing = "SELECTIVE_UPTREND", "🟢/🟡 偏多輪動 (75%–100%)", 100, "FP (1.0%) • SDD 上限 -3%至-5% • 嚴禁主動沽空"
        directive = f"⚡【PM 精選輪動】Macro Health {health_score}/100 | QT 燈號 {qt_total}/12 ({qt_label})，優先揀選 Leading 賽道 + RS 領先破頂龍頭。"
    elif health_score >= 42 or qt_light == "YELLOW":
        regime, regime_label, exp_cap, sizing = "CHOPPY_DIVERGENCE", "🟡 黃燈輪動控倉 (50%–75%)", 75, "0.75%–0.85% 風險 • SDD 上限 -3% • 黃燈禁空"
        directive = f"⚠️【PM 黃燈控倉】Macro Health {health_score}/100 | QT 燈號 {qt_total}/12 ({qt_label})，維持 50%–75% 精選多頭，達 +1.5R 推保本釋放 SDD，黃燈暫不主動沽空！"
    else:
        regime, regime_label, exp_cap, sizing = "BEARISH_STRESS", "🔴 紅燈防守 (<50% 多頭 • 啟動領先空頭)", 35, "多頭 <50% • SDD 上限 -2% • 可開 Stage 3 領先空頭"
        directive = f"🚨【PM 紅燈防守】Macro Health {health_score}/100 | QT 燈號 {qt_total}/12 ({qt_label})，多頭壓低至 <50%，並可按紀律啟動 ⚡ Stage 3 領先空頭對沖！"

    # Bind FTD & Distribution Day Signal directly into final PM Exposure Cap!
    if ftd_code in ("CASH_WAIT_FTD", "REDUCE_DD"):
        exp_cap = min(exp_cap, ftd_cap)
    elif ftd_code == "ENTER_FTD_CAUTIOUS":
        exp_cap = min(max(exp_cap, 50), ftd_cap)
    elif ftd_code == "ENTER_FTD":
        exp_cap = min(max(exp_cap, 75), ftd_cap)
    elif ftd_code == "SCALE_UP" and qt_light == "GREEN":
        exp_cap = max(exp_cap, 100)
    else:
        exp_cap = min(exp_cap, ftd_cap)
    directive = f"{ftd_badge} — {ftd_summary}"

    # Curated Market-Wide Technical Analysis & Risk Alerts (consolidated: max 1 crisp line per index + key macro warnings!)
    macro_ta_alerts = []
    for short_lbl, idx_sym, idx_info in [("NASDAQ 100", "QQQ", qqq_idx_info), ("S&P 500", "SPY", spx_idx_info)]:
        sigs = idx_info.get("taSignals", [])
        if not sigs:
            continue
        top_level = "critical" if any(s["level"] == "critical" for s in sigs) else ("warning" if any(s["level"] == "warning" for s in sigs) else "bull")
        primary_tag = f"{short_lbl} {sigs[0]['tag']}"
        parts = []
        if idx_info.get("deathCross"):
            dt_note = f"（{idx_info['maCrossDate']} 觸發）" if idx_info.get("maCrossDate") else ""
            parts.append(f"50MA (${idx_info['sma50']}) < 200MA (${idx_info['sma200']}){dt_note}")
        elif idx_info.get("imminentDeathCross"):
            parts.append(f"50MA 向下逼近 200MA（僅距 +{idx_info['ma50Vs200Pct']}%）")
        elif idx_info.get("goldenCrossRecent"):
            parts.append(f"50MA 於 {idx_info['maCrossDate']} 上穿 200MA")
        if not idx_info.get("above200") and not idx_info.get("above50"):
            parts.append(f"收盤 ${idx_info['lastClose']} 失守 50/200MA")
        elif not idx_info.get("above200"):
            parts.append(f"收盤失守 200MA (${idx_info['sma200']})")
        elif not idx_info.get("above50"):
            parts.append(f"收盤失守 50MA (${idx_info['sma50']})")
        if idx_info.get("ema10Below21"):
            parts.append("10/21E 短線死叉")
        elif idx_info.get("extAbove50Pct") is not None and idx_info["extAbove50Pct"] >= 7.0:
            parts.append(f"高於 50MA +{idx_info['extAbove50Pct']}% 乖離偏大")
        macro_ta_alerts.append({
            "level": top_level,
            "tag": primary_tag,
            "text": f"{idx_sym}：" + " • ".join(parts)
        })
    if (spx_idx_info.get("above50") or qqq_idx_info.get("above50")) and (spx50_cur < 50.0 or ndx50_cur < 50.0):
        macro_ta_alerts.append({
            "level": "warning",
            "tag": "⚠️ 指數市寬背離",
            "text": f"大市指數站上 50MA，但僅 {spx50_cur}% SPX / {ndx50_cur}% NDX 成分股高於 50MA，屬權重股拉升，切忌盲目滿倉！"
        })
    if len(defensive_leading) >= 2:
        macro_ta_alerts.append({
            "level": "warning",
            "tag": "🛡️ 防禦板塊領跑",
            "text": f"{' / '.join(defensive_leading)} 處於 Leading 強勢象限，資金有避險跡象，進攻股宜嚴守止蝕並逢高鎖利！"
        })
    if vix_term_ratio is not None and vix_term_ratio >= 1.0:
        macro_ta_alerts.append({
            "level": "critical",
            "tag": "🚨 VIX 倒掛警戒",
            "text": f"VIX / VIX3M = {vix_term_ratio}（≥1.0 逆價差），短期恐慌升溫，嚴禁追高！"
        })
    if ccc_oas is not None and ccc_oas > 8.0:
        macro_ta_alerts.append({
            "level": "warning",
            "tag": "⚠️ 垃圾債信用偏緊",
            "text": f"FRED CCC 違約息差達 {ccc_oas}%（>8.0% 警線），高槓桿/弱基本面股風險高，只揀強現金流龍頭！"
        })

    return {
        "healthScore": health_score,
        "regime": regime,
        "regimeLabel": regime_label,
        "recommendedExposurePct": exp_cap,
        "recommendedSizing": sizing,
        "pmPortfolioDirective": directive,
        "ftdExposureSignal": ftd_exposure_signal,
        "taAlerts": macro_ta_alerts,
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
        "qtLight": qt_light_obj,
        "dataIntegrity": data_integrity,
        "statusSummary": status_summary,
        "indicators": indicators,
        "breadth": breadth_stats
    }


def get_us_universe_with_index_tags():
    headers = {"User-Agent": "Mozilla/5.0"}
    sp500_set, ndx100_set, all_tickers = set(), set(), set()
    stock_meta = fetch_nasdaq_stock_metadata()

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
                    "industry": prev.get("industry") or (row.get("GICS Sub-Industry") or "").strip(),
                    "marketCapB": prev.get("marketCapB")
                }
    except Exception:
        pass

    for ndx_url in [
        "https://raw.githubusercontent.com/fja05680/sp500/master/nasdaq100.csv",
        "https://raw.githubusercontent.com/Gary-Strauss/NASDAQ100_Constituents/main/nasdaq100_constituents.csv"
    ]:
        try:
            txt = http_get_text(ndx_url, headers=headers, timeout=12)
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
            raw = http_get_text(url, headers=headers, timeout=20)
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


def analyze_canonical_base_pattern(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    vol: pd.Series,
    cur_close: float,
    cur_vol: float,
    avg_vol_50: float,
    closing_range: float,
    vdu_ratio: float,
    is_pocket_pivot: bool,
    is_bgu: bool,
    is_monster_gap: bool,
    double_inside_bar: bool,
    surge_40d: float,
    dist_high_pct: float,
    contraction_ratio: float,
    range_10d_pct: float,
    dist_ema21: float,
    ema10: float,
    ema21: float,
    sma50: float,
):
    """
    Canonical TraderLion / Jack Corsellis / IBD / Minervini multi-pattern,
    structural Pivot, and 4-state Volume-Price analyzer.
    """
    n = len(close)
    highs = high.values.astype(float)
    lows = low.values.astype(float)
    closes = close.values.astype(float)
    vols = vol.values.astype(float)

    vol50 = max(1.0, float(avg_vol_50))
    vol_today_x = round(cur_vol / vol50, 2)
    vol_3d_x = round(float(vols[-3:].mean()) / vol50, 2) if n >= 3 else vol_today_x
    vol_5d_x = round(float(vols[-5:].mean()) / vol50, 2) if n >= 5 else vol_today_x

    # 1. Structural Swing-Wave VCP Contractions over last ~70 bars
    win = min(75, max(20, n - 2))
    sh = highs[-win:]
    sl = lows[-win:]
    sv = vols[-win:]
    m = len(sh)
    peak_val = float(sh[:-2].max()) if m > 3 else float(sh.max())
    peak_idx = max(i for i in range(max(1, m - 2)) if sh[i] == peak_val)

    swings = [("H", peak_idx, peak_val)]
    for i in range(peak_idx + 2, m - 1):
        if sh[i] >= sh[max(peak_idx, i - 2):i].max() and sh[i] >= sh[i + 1:min(m, i + 3)].max():
            swings.append(("H", i, float(sh[i])))
        if sl[i] <= sl[max(peak_idx, i - 2):i].min() and sl[i] <= sl[i + 1:min(m, i + 3)].min():
            swings.append(("L", i, float(sl[i])))

    waves = []
    cur_h = (peak_idx, peak_val)
    cur_l = None
    for typ, idx, val in swings[1:]:
        if typ == "L":
            if cur_l is None or val < cur_l[1]:
                cur_l = (idx, val)
        elif typ == "H":
            if cur_l is not None:
                depth = (cur_h[1] - cur_l[1]) / cur_h[1] * 100.0 if cur_h[1] > 0 else 0.0
                if depth >= 2.5:
                    w_vol = float(sv[cur_h[0]:cur_l[0] + 1].mean()) / vol50
                    waves.append({"hi": round(cur_h[1], 2), "lo": round(cur_l[1], 2), "depth": round(depth, 1), "vol_x": round(w_vol, 2)})
                cur_h = (idx, val)
                cur_l = None
            elif val > cur_h[1]:
                cur_h = (idx, val)
    if cur_l is not None and len(waves) < 5:
        depth = (cur_h[1] - cur_l[1]) / cur_h[1] * 100.0 if cur_h[1] > 0 else 0.0
        if depth >= 2.0:
            w_vol = float(sv[cur_h[0]:cur_l[0] + 1].mean()) / vol50
            waves.append({"hi": round(cur_h[1], 2), "lo": round(cur_l[1], 2), "depth": round(depth, 1), "vol_x": round(w_vol, 2)})

    if len(waves) > 4:
        waves = waves[-4:]
    wave_depths = [w["depth"] for w in waves]
    tight_7d_hi = float(sh[-7:-1].max()) if m >= 7 else float(sh[:-1].max())
    tight_7d_lo = float(sl[-7:].min()) if m >= 7 else float(sl.min())
    tight_7d_pct = round(((tight_7d_hi - tight_7d_lo) / tight_7d_hi) * 100.0, 1) if tight_7d_hi > 0 else 0.0

    vcp_contracting = False
    if len(wave_depths) >= 2 and wave_depths[-1] < wave_depths[0] * 0.80 and wave_depths[-1] <= 12.5:
        vcp_contracting = True
    elif len(wave_depths) >= 1 and tight_7d_pct <= 8.5 and tight_7d_pct < wave_depths[0] * 0.68:
        vcp_contracting = True

    # 2. Detect Canonical O'Neil / Minervini / TraderLion Base Patterns
    default_piv = round(float(highs[-11:-1].max()) if n >= 11 else float(highs.max()), 2)
    default_sl = round(float(lows[-10:].min()) * 0.995, 2)
    struct_pivot = default_piv
    struct_sl = default_sl
    base_high = round(peak_val, 2)
    pattern_code = "BASE"
    pattern_name = ""
    pattern_detail = ""

    # (A) High Tight Flag (HTF / Power Play): 4-8w surge >= 50% (strict >= 90%), tight flag <= 22%
    flag_hi = float(highs[-20:-1].max()) if n >= 21 else default_piv
    flag_lo = float(lows[-15:].min()) if n >= 15 else default_sl
    flag_depth = (flag_hi - flag_lo) / flag_hi * 100.0 if flag_hi > 0 else 99.0
    is_htf = bool(surge_40d >= 0.50 and dist_high_pct <= 22.0 and flag_depth <= 22.0 and range_10d_pct <= 0.22 and contraction_ratio <= 0.88)

    # (B) Double Bottom (W-Base): >= 7 weeks (35-95 bars), 2nd low undercuts 1st low, middle peak in upper half
    is_w_base = False
    w_mid_peak = 0.0
    w_r_low = 0.0
    if n >= 50:
        w_win = min(90, n - 2)
        wh = highs[-w_win:-1]
        wl = lows[-w_win:-1]
        wn = len(wl)
        split = wn // 2
        if split >= 12:
            l1_idx = int(wl[:split].argmin())
            l1_val = float(wl[l1_idx])
            l2_rel = int(wl[split:].argmin())
            l2_idx = split + l2_rel
            l2_val = float(wl[l2_idx])
            if l2_idx - l1_idx >= 12 and l2_idx < wn - 2:
                mid_seg = wh[l1_idx:l2_idx + 1]
                m_val = float(mid_seg.max())
                b_hi = float(wh.max())
                b_lo = min(l1_val, l2_val)
                b_depth = (b_hi - b_lo) / b_hi if b_hi > 0 else 1.0
                mid_pos = (m_val - b_lo) / max(1e-6, b_hi - b_lo)
                if 0.12 <= b_depth <= 0.42 and l2_val <= l1_val * 1.015 and mid_pos >= 0.48 and cur_close >= m_val * 0.92 and cur_close <= m_val * 1.08:
                    is_w_base = True
                    w_mid_peak = round(m_val, 2)
                    w_r_low = round(l2_val * 0.995, 2)
                    base_high = round(b_hi, 2)

    # (C) Cup with Handle (CWH): 35-130 bars U-cup (12%-38% depth) + handle in upper half (3%-15% depth) + VDU
    is_cwh = False
    cwh_pivot = 0.0
    cwh_sl = 0.0
    cup_depth_pct = 0.0
    if n >= 55:
        c_win = min(130, n - 2)
        ch = highs[-c_win:-1]
        cl = lows[-c_win:-1]
        cn = len(ch)
        h_len = min(15, max(5, cn // 6))
        cup_h = ch[:-h_len]
        cup_l = cl[:-h_len]
        hdl_h = ch[-h_len:]
        hdl_l = cl[-h_len:]
        if len(cup_h) >= 25:
            cup_hi = float(cup_h.max())
            cup_lo = float(cup_l.min())
            cup_depth = (cup_hi - cup_lo) / cup_hi if cup_hi > 0 else 0.0
            cup_mid = (cup_hi + cup_lo) / 2.0
            hdl_hi = float(hdl_h.max())
            hdl_lo = float(hdl_l.min())
            hdl_depth = (hdl_hi - hdl_lo) / hdl_hi if hdl_hi > 0 else 1.0
            if (0.12 <= cup_depth <= 0.38 and hdl_hi >= cup_hi * 0.88 and hdl_lo >= cup_mid and
                    0.025 <= hdl_depth <= 0.15 and cur_close >= hdl_lo and (vdu_ratio <= 0.92 or vol_3d_x <= 0.85)):
                is_cwh = True
                cwh_pivot = round(hdl_hi, 2)
                cwh_sl = round(hdl_lo * 0.995, 2)
                cup_depth_pct = round(cup_depth * 100.0, 1)
                base_high = round(cup_hi, 2)

    # (D) 3-Weeks Tight (3WT): 3 consecutive weekly closes within <= 1.6%
    is_3wt = False
    wt_pivot = 0.0
    wt_sl = 0.0
    if n >= 20:
        wk_closes = [float(closes[-1]), float(closes[-6]), float(closes[-11])]
        w_min, w_max = min(wk_closes), max(wk_closes)
        if w_min > 0 and ((w_max - w_min) / w_min) <= 0.016 and cur_close >= ema21 * 0.99:
            is_3wt = True
            wt_pivot = round(float(highs[-16:-1].max()), 2)
            wt_sl = round(float(lows[-15:].min()) * 0.995, 2)

    # (E) Flat Base: >= 5 weeks (25 bars) horizontal box <= 15.5% range above 50SMA
    is_flat_base = False
    fb_pivot = 0.0
    fb_sl = 0.0
    fb_range_pct = 0.0
    if n >= 27:
        fb_hi = float(highs[-26:-1].max())
        fb_lo = float(lows[-26:-1].min())
        fb_rng = (fb_hi - fb_lo) / fb_hi if fb_hi > 0 else 1.0
        if fb_rng <= 0.155 and cur_close >= sma50 * 0.99 and (vdu_ratio <= 0.95 or vol_3d_x <= 0.85):
            is_flat_base = True
            fb_pivot = round(fb_hi, 2)
            fb_sl = round(fb_lo * 0.995, 2)
            fb_range_pct = round(fb_rng * 100.0, 1)

    if is_monster_gap or is_bgu:
        pattern_code = "BGU"
        pattern_name = "Monster Gap" if is_monster_gap else "Buyable Gap Up (BGU)"
        struct_pivot = round(float(highs[-1]), 2)
        struct_sl = round(float(lows[-1]) * 0.995, 2)
    elif is_htf:
        pattern_code = "HTF"
        pattern_name = "High Tight Flag (HTF)" if surge_40d >= 0.90 else "Power Play / Mini-HTF"
        struct_pivot = round(flag_hi, 2)
        struct_sl = round(max(flag_lo, tight_7d_lo) * 0.995, 2)
        pattern_detail = f"近 8 週急升 +{round(surge_40d * 100)}% 後高位收窄（旗面回調 {round(flag_depth, 1)}%），結構 Pivot ${struct_pivot}。"
    elif is_cwh:
        pattern_code = "CWH"
        pattern_name = "Cup-with-Handle (杯柄形態)"
        struct_pivot = cwh_pivot
        struct_sl = cwh_sl
        pattern_detail = f"完成 {cup_depth_pct}% 圓弧杯底並於上半部築出緊湊杯柄（量能 {vol_3d_x}x），杯柄頂 Pivot ${struct_pivot}。"
    elif is_w_base:
        pattern_code = "W_BASE"
        pattern_name = "Double Bottom (W底洗盤)"
        struct_pivot = w_mid_peak
        struct_sl = round(max(w_r_low, tight_7d_lo * 0.995), 2)
        pattern_detail = f"完成雙底 W 形且右腳洗盤（Undercut），中軸頂 Pivot ${struct_pivot}。"
    elif vcp_contracting and len(wave_depths) >= 2:
        t_cnt = len(wave_depths)
        pattern_code = "VCP_3T" if t_cnt >= 3 else "VCP_2T"
        pattern_name = f"Classic {t_cnt}T VCP (波浪收縮)"
        struct_pivot = round(waves[-1]["hi"], 2)
        struct_sl = round(min(waves[-1]["lo"], tight_7d_lo) * 0.995, 2)
        wave_str = " → ".join(f"-{d}%" for d in wave_depths)
        pattern_detail = f"偵測到 {t_cnt} 段遞減收縮（{wave_str}），近 3 日量能 {vol_3d_x}x，右側收窄 Pivot ${struct_pivot}。"
    elif is_3wt:
        pattern_code = "3WT"
        pattern_name = "3-Weeks Tight (三週緊湊)"
        struct_pivot = wt_pivot
        struct_sl = wt_sl
        pattern_detail = f"連續 3 週收盤高度緊湊（≤1.6%），代表機構鎖倉零拋壓，突破 Pivot ${struct_pivot}。"
    elif is_flat_base:
        pattern_code = "FLAT_BASE"
        pattern_name = "Flat Base (平底箱體)"
        struct_pivot = fb_pivot
        struct_sl = fb_sl
        pattern_detail = f"5 週以上平底橫盤（箱體總波幅僅 {fb_range_pct}%，量能 {vol_3d_x}x），箱頂 Pivot ${struct_pivot}。"
    elif double_inside_bar:
        pattern_code = "VCP_2T"
        pattern_name = "Double Inside Bar (日線VCP共振)"
        struct_pivot = round(float(highs[-3]), 2) if n >= 3 else default_piv
        struct_sl = round(float(lows[-3]) * 0.995, 2) if n >= 3 else default_sl
    elif contraction_ratio <= 0.68 and vdu_ratio <= 0.80:
        pattern_code = "VCP_3T"
        pattern_name = "Classic VCP (緊湊縮量)"
        struct_pivot = round(tight_7d_hi, 2)
        struct_sl = round(tight_7d_lo * 0.995, 2)
    elif abs(dist_ema21) <= 3.0 and range_10d_pct <= 0.09:
        pattern_code = "FLAT_BASE"
        pattern_name = "21EMA Tight Shelf"
        struct_pivot = round(tight_7d_hi, 2)
        struct_sl = round(tight_7d_lo * 0.995, 2)

    if struct_pivot <= 0 or struct_pivot < cur_close * 0.72 or struct_pivot > cur_close * 1.30:
        struct_pivot = default_piv
    if struct_sl <= 0 or struct_sl >= struct_pivot * 0.995:
        struct_sl = round(min(default_sl, struct_pivot * 0.94), 2)

    # 3. 4-State TraderLion / IBD Volume-Price State Classification
    dist_struct_pct = round(((cur_close / struct_pivot) - 1.0) * 100.0, 2) if struct_pivot > 0 else 0.0
    t1_vol_x = waves[0]["vol_x"] if waves else 1.0
    is_dry_vs_t1 = bool(vol_3d_x <= t1_vol_x * 0.75) if t1_vol_x > 0 else False
    is_vdu_pocket = bool((vol_3d_x <= 0.78 or vol_5d_x <= 0.78 or vol_today_x <= 0.72 or is_dry_vs_t1))

    if cur_close >= struct_pivot * 0.995 and vol_today_x >= 1.40 and closing_range >= 0.55:
        volume_state = "BREAKOUT_CONFIRMED"
        volume_state_label = "🟢 放量真突破"
    elif cur_close >= struct_pivot * 1.003 and vol_today_x < 1.00:
        volume_state = "LOW_VOL_BREAKOUT"
        volume_state_label = "⚠️ 無量假破風險"
    elif is_pocket_pivot and cur_close >= struct_pivot * 0.93:
        volume_state = "POCKET_PIVOT"
        volume_state_label = "🔵 機構點火 PPV"
    elif -5.5 <= dist_struct_pct <= 1.8 and is_vdu_pocket:
        volume_state = "COILED_VDU"
        volume_state_label = "🟠 縮量蓄勢 VDU"
    else:
        volume_state = "NEUTRAL"
        volume_state_label = "⚪ 整理觀察"

    wave_text = ""
    if wave_depths:
        wave_text = f"{len(wave_depths)}T: " + " → ".join(f"-{d}%" for d in wave_depths)
    elif tight_7d_pct > 0:
        wave_text = f"近7日波幅 {tight_7d_pct}%"

    # 4. 3-Point Trendline Breakdown / Breakout Detector & Explicit VPA (價升量漲 / 價跌量縮 / 價跌量增)
    prev_c = float(closes[-2]) if n >= 2 else cur_close
    up_5_vols = [float(vols[k]) for k in range(max(1, n - 5), n) if closes[k] > closes[k - 1]]
    dn_5_vols = [float(vols[k]) for k in range(max(1, n - 5), n) if closes[k] < closes[k - 1]]
    avg_up5 = (sum(up_5_vols) / len(up_5_vols)) if up_5_vols else 0.0
    avg_dn5 = (sum(dn_5_vols) / len(dn_5_vols)) if dn_5_vols else 0.0
    ret_5d = (cur_close / float(closes[-6]) - 1.0) if n >= 6 and closes[-6] > 0 else 0.0

    if (cur_close > prev_c and vol_today_x >= 1.25 and closing_range >= 0.55) or (ret_5d > 0.015 and avg_up5 > 0 and avg_dn5 > 0 and avg_up5 >= avg_dn5 * 1.30 and cur_close >= prev_c * 0.995):
        vpa_action = "PRICE_UP_VOL_UP"
        vpa_action_label = "📈 價升量漲"
    elif cur_close < prev_c and vol_today_x >= 1.25 and closing_range <= 0.45:
        vpa_action = "PRICE_DOWN_VOL_UP"
        vpa_action_label = "⚠️ 價跌量增"
    elif cur_close <= prev_c * 1.002 and (vol_today_x <= 0.78 or vol_3d_x <= 0.75):
        vpa_action = "PRICE_DOWN_VOL_DOWN"
        vpa_action_label = "📉 價跌量縮"
    else:
        vpa_action = "NEUTRAL"
        vpa_action_label = ""

    # Strict 3-Point Trendline Breakdown (Ascending Support) or Breakout (Descending Resistance)
    tl_signal = None
    tl_win = min(75, n)
    if tl_win >= 25:
        th = highs[-tl_win:]
        tl = lows[-tl_win:]
        tc = closes[-tl_win:]
        sw_lows = []
        sw_highs = []
        for i in range(2, tl_win - 2):
            if tl[i] <= tl[i - 1] and tl[i] <= tl[i - 2] and tl[i] <= tl[i + 1] and tl[i] <= tl[i + 2]:
                sw_lows.append((i, float(tl[i])))
            if th[i] >= th[i - 1] and th[i] >= th[i - 2] and th[i] >= th[i + 1] and th[i] >= th[i + 2]:
                sw_highs.append((i, float(th[i])))

        # Check 3-Point Ascending Support Trendline BREAKDOWN (Bearish)
        best_bd = None
        for a_idx in range(len(sw_lows)):
            i1, y1 = sw_lows[a_idx]
            for b_idx in range(a_idx + 1, len(sw_lows)):
                i2, y2 = sw_lows[b_idx]
                if i2 - i1 < 10 or y2 <= y1 * 1.015:
                    continue
                slope = (y2 - y1) / float(i2 - i1)
                touches = []
                for idx_s, val_s in sw_lows:
                    if idx_s < i1 - 2 or idx_s > tl_win - 3:
                        continue
                    pred = y1 + slope * (idx_s - i1)
                    if pred > 0 and abs(val_s - pred) / pred <= 0.015:
                        if not touches or (idx_s - touches[-1][0]) >= 5:
                            touches.append((idx_s, val_s))
                if len(touches) >= 3:
                    # Verify no prior close broke > 2% below trendline before last 3 bars
                    prior_ok = True
                    for k in range(i1, tl_win - 3):
                        pred_k = y1 + slope * (k - i1)
                        if tc[k] < pred_k * 0.978:
                            prior_ok = False
                            break
                    line_now = y1 + slope * ((tl_win - 1) - i1)
                    if prior_ok and tc[-1] < line_now * 0.992 and tc[-1] > line_now * 0.88:
                        if best_bd is None or len(touches) > best_bd["touchesCount"]:
                            best_bd = {
                                "type": "TL_BREAKDOWN",
                                "label": f"📉 {len(touches)}點上升趨勢線跌穿",
                                "touchesCount": len(touches),
                                "lineNow": round(line_now, 2),
                                "slopePctPerBar": round((slope / y1) * 100.0, 3),
                            }
        # Check 3-Point Descending Resistance Trendline BREAKOUT (Bullish)
        best_bo = None
        for a_idx in range(len(sw_highs)):
            i1, y1 = sw_highs[a_idx]
            for b_idx in range(a_idx + 1, len(sw_highs)):
                i2, y2 = sw_highs[b_idx]
                if i2 - i1 < 10 or y2 >= y1 * 0.985:
                    continue
                slope = (y2 - y1) / float(i2 - i1)
                touches = []
                for idx_s, val_s in sw_highs:
                    if idx_s < i1 - 2 or idx_s > tl_win - 3:
                        continue
                    pred = y1 + slope * (idx_s - i1)
                    if pred > 0 and abs(val_s - pred) / pred <= 0.015:
                        if not touches or (idx_s - touches[-1][0]) >= 5:
                            touches.append((idx_s, val_s))
                if len(touches) >= 3:
                    prior_ok = True
                    for k in range(i1, tl_win - 3):
                        pred_k = y1 + slope * (k - i1)
                        if tc[k] > pred_k * 1.022:
                            prior_ok = False
                            break
                    line_now = y1 + slope * ((tl_win - 1) - i1)
                    if prior_ok and tc[-1] > line_now * 1.004 and tc[-1] < line_now * 1.12 and closing_range >= 0.50:
                        if best_bo is None or len(touches) > best_bo["touchesCount"]:
                            best_bo = {
                                "type": "TL_BREAKOUT",
                                "label": f"📈 {len(touches)}點下降趨勢線突破",
                                "touchesCount": len(touches),
                                "lineNow": round(line_now, 2),
                                "slopePctPerBar": round((slope / y1) * 100.0, 3),
                            }
        tl_signal = best_bo or best_bd

    # 5. 3-Stage Pattern Maturity & Early-Forming Preparation Radar
    dist_base_hi = round(((cur_close / base_high) - 1.0) * 100.0, 1) if base_high > 0 else 0.0
    if cur_close > struct_pivot * 1.05:
        pattern_stage = "EXTENDED"
        pattern_stage_label = "⚠️ 已延伸忌高追"
        early_note = f"現價已高過結構 Pivot ${struct_pivot} 達 +{dist_struct_pct:.1f}%，切忌高位追入，等回調 10/21EMA 再部署。"
    elif cur_close >= struct_pivot * 0.995:
        pattern_stage = "BREAKOUT"
        pattern_stage_label = "🚀 已突破 Pivot"
        if volume_state == "BREAKOUT_CONFIRMED":
            early_note = f"已放量突破結構 Pivot ${struct_pivot}（Vol {vol_today_x}x ≥ 1.4x），屬有效買入區（B1: ${struct_pivot}–${round(struct_pivot*1.01, 2)}）。"
        elif volume_state == "LOW_VOL_BREAKOUT":
            early_note = f"雖已越過 Pivot ${struct_pivot} 但成交量僅 {vol_today_x}x（<1.0x），屬無量假破風險，等放量確認先加碼。"
        else:
            early_note = f"正貼近 Pivot ${struct_pivot} 嘗試突破（Vol {vol_today_x}x），觀察尾市能否放量站穩。"
    elif -5.5 <= dist_struct_pct < -0.5 and (is_vdu_pocket or is_pocket_pivot or pattern_code in ("HTF", "CWH", "W_BASE", "VCP_3T", "VCP_2T", "FLAT_BASE", "3WT")):
        pattern_stage = "READY_AT_PIVOT"
        pattern_stage_label = "🔥 已成形待爆"
        early_note = f"形態緊湊且距結構 Pivot ${struct_pivot} 僅 {abs(dist_struct_pct):.1f}%（3D量 {vol_3d_x}x），可提前掛 Stop-Limit 買單：觸發 ${struct_pivot} / 限價上限 ${round(struct_pivot*1.01, 2)}。"
    else:
        pattern_stage = "EARLY_FORMING"
        pattern_stage_label = "🌱 早期形成中"
        if -15.0 <= dist_base_hi <= -4.5 and cur_close >= sma50 * 0.98:
            early_note = f"正在底座上半部修復（距底座頂 ${base_high} {dist_base_hi:.1f}%），留意未來 1–2 週會否縮量築出右側杯柄/VCP 小平台，提早納入觀察清單。"
        elif len(wave_depths) >= 1:
            early_note = f"已完成第 {len(wave_depths)} 段收縮（{wave_text}），距右側 Pivot ${struct_pivot} 尚有 {abs(dist_struct_pct):.1f}%，等右側進一步縮量收窄再掛限價單。"
        else:
            early_note = f"處於上升趨勢整固初期，距結構壓力位 ${struct_pivot} 尚有 {abs(dist_struct_pct):.1f}%，持續觀察量縮收斂信號。"

    return {
        "pivotPrice": struct_pivot,
        "baseHigh": base_high,
        "stopLoss": struct_sl,
        "patternCode": pattern_code,
        "patternName": pattern_name,
        "patternDetail": pattern_detail,
        "patternStage": pattern_stage,
        "patternStageLabel": pattern_stage_label,
        "earlyFormingNote": early_note,
        "vcpWaves": wave_depths,
        "vcpWaveText": wave_text,
        "tightPocketPct": tight_7d_pct,
        "volumeState": volume_state,
        "volumeStateLabel": volume_state_label,
        "vpaAction": vpa_action,
        "vpaActionLabel": vpa_action_label,
        "trendlineSignal": tl_signal,
        "vol3dRatio": vol_3d_x,
        "isCwh": is_cwh,
        "isWBase": is_w_base,
        "isHtf": is_htf,
        "is3wt": is_3wt,
        "isFlatBase": is_flat_base,
    }


def evaluate_stock_and_collect_breadth(df, sym, sp500_set, ndx100_set, spy_ret_3m, spy_ret_6m, spy_close_norm, b_acc, universe_rs_raw, universe_ad_raw, ndx_ret_3m=0.05, soxx_ret_3m=0.05):
    close = extract_series(df, "Close")
    high = extract_series(df, "High")
    low = extract_series(df, "Low")
    open_s = extract_series(df, "Open")
    vol = extract_series(df, "Volume")

    min_len = min(len(close), len(high), len(low), len(vol), len(open_s))
    if min_len < 205:
        return None, None

    close = close.iloc[-min_len:]
    high = high.iloc[-min_len:]
    low = low.iloc[-min_len:]
    open_s = open_s.iloc[-min_len:]
    vol = vol.iloc[-min_len:]

    cur_close = safe_float(close.iloc[-1], 0.0)
    prev_close = safe_float(close.iloc[-2], cur_close)
    cur_open = safe_float(open_s.iloc[-1], cur_close)
    cur_high = safe_float(high.iloc[-1], cur_close)
    cur_low = safe_float(low.iloc[-1], cur_close)
    cur_vol = safe_float(vol.iloc[-1], 0.0)
    if cur_close <= 0:
        return None, None

    ema10 = safe_float(close.ewm(span=10, adjust=False).mean().iloc[-1], cur_close)
    ema20 = safe_float(close.ewm(span=20, adjust=False).mean().iloc[-1], cur_close)
    ema21 = safe_float(close.ewm(span=21, adjust=False).mean().iloc[-1], cur_close)
    sma10_prev = safe_float(close.rolling(10).mean().iloc[-2], prev_close)
    sma20 = safe_float(close.rolling(20).mean().iloc[-1], cur_close)
    sma21 = safe_float(close.rolling(21).mean().iloc[-1], cur_close)
    sma50_s = close.rolling(50).mean()
    sma50 = safe_float(sma50_s.iloc[-1], cur_close)
    sma50_10d = safe_float(sma50_s.iloc[-11], sma50)
    sma150_s = close.rolling(150).mean()
    sma150 = safe_float(sma150_s.iloc[-1], cur_close)
    sma150_20d = safe_float(sma150_s.iloc[-21], sma150)
    sma150_up = bool(sma150 > sma150_20d)
    sma200 = safe_float(close.rolling(200).mean().iloc[-1], cur_close)

    high_52w = safe_float(high.tail(252).max(), cur_close)
    low_52w = safe_float(low.tail(252).min(), cur_close)

    b_acc["validTotal"] += 1
    if cur_high >= high_52w * 0.995:
        b_acc["uniNewHighs"] += 1
    if cur_low <= low_52w * 1.005:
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

    # IBD-style Weighted 12M Return for Universe 1–99 RS Rating
    r3 = (cur_close / float(close.iloc[-63])) - 1.0 if len(close) >= 64 else 0.0
    r6 = (cur_close / float(close.iloc[-126])) - 1.0 if len(close) >= 127 else r3
    r9 = (cur_close / float(close.iloc[-189])) - 1.0 if len(close) >= 190 else r6
    r12 = (cur_close / float(close.iloc[-250])) - 1.0 if len(close) >= 251 else r9
    ibd_rs_raw = 0.40 * r3 + 0.20 * r6 + 0.20 * r9 + 0.20 * r12
    universe_rs_raw[sym] = ibd_rs_raw
    if "latestPrices" in b_acc and cur_close > 0:
        b_acc["latestPrices"][sym] = round(cur_close, 2)

    # 50-Day Up/Down Volume Ratio (for Universe A/D Proxy & Pure Alpha)
    c_tail = close.tail(50)
    v_tail = vol.tail(50)
    diff_tail = c_tail.diff()
    up_vol = safe_float(v_tail[diff_tail > 0].sum(), 0.0)
    down_vol = safe_float(v_tail[diff_tail < 0].sum(), 0.0)
    ud_vol_ratio = round(up_vol / down_vol, 2) if down_vol > 0 else 1.5
    universe_ad_raw[sym] = ud_vol_ratio

    # 累積 30 日每日市寬歷史曲線
    hist_idx = b_acc.get("histIndex")
    c_norm = None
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
                s50_norm = c_norm.rolling(50).mean()
                valid_m = c_norm.notna() & s50_norm.notna()
                abv50_m = (c_norm > s50_norm) & valid_m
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

    if cur_close <= 1.0:
        return None, None

    avg_vol_5 = safe_float(vol.tail(5).mean(), 0.0)
    avg_vol_10 = safe_float(vol.tail(10).mean(), 0.0)
    avg_vol_50 = safe_float(vol.tail(50).mean(), 0.0)
    avg_vol_60 = safe_float(vol.tail(60).mean(), 0.0)
    dollar_vol_today = cur_close * cur_vol
    dollar_vol_50 = cur_close * avg_vol_50
    pct_from_high = ((cur_close / high_52w) - 1.0) * 100.0 if high_52w > 0 else -100.0
    closing_range = round((cur_close - cur_low) / (cur_high - cur_low), 3) if cur_high > cur_low else 0.5
    rs_alpha = ((r3 - spy_ret_3m) * 0.6 + (r6 - spy_ret_6m) * 0.4) * 100.0

    # ==================== SHORT CANDIDATE CHECK (M09 + L047 + Stage 4 Death Cross) ====================
    short_cand = None
    if cur_close >= 10.0 and avg_vol_50 >= 750_000 and low_52w > 0:
        prior_runup = high_52w / low_52w
        is_death_cross = bool(sma50 < sma200)
        is_mega = bool(sym in sp500_set or sym in ndx100_set)
        qual_decline = bool(
            cur_close < sma50 and (
                (prior_runup >= 1.50 and -60.0 <= pct_from_high <= -10.0) or
                ((is_death_cross or is_mega) and -60.0 <= pct_from_high <= -5.0)
            )
        )
        if qual_decline:
            # Setup 1: LSBF (50SMA 放量破位 — today or within last 3 bars)
            lsbf_hit = False
            for k in range(-3, 0):
                c_k = float(close.iloc[k])
                c_prev = float(close.iloc[k - 1])
                s50_k = safe_float(sma50_s.iloc[k], c_k)
                v_k = float(vol.iloc[k])
                h_k, l_k = float(high.iloc[k]), float(low.iloc[k])
                cr_k = (c_k - l_k) / (h_k - l_k) if h_k > l_k else 0.5
                if c_k < s50_k and (c_prev >= s50_k * 0.985) and v_k >= avg_vol_50 * 1.25 and cr_k <= 0.45 and sma50 <= sma50_10d * 1.01:
                    lsbf_hit = True
                    break

            # Setup 2: Wedging Up / 阻力位反抽轉弱 (rally into 20EMA/50SMA on weak vol + turn down)
            dist_ema20 = abs(cur_close - ema20) / ema20 if ema20 > 0 else 1.0
            dist_sma50 = abs(cur_close - sma50) / sma50 if sma50 > 0 else 1.0
            near_res = (dist_ema20 <= 0.04 or dist_sma50 <= 0.04)
            wedge_hit = bool(
                near_res and cur_close < sma200 * 1.05 and
                avg_vol_5 < avg_vol_50 * 1.00 and
                (cur_close < prev_close or closing_range <= 0.40)
            )

            # Setup 0: Early Stage 3 Leading Deterioration (BEFORE lagging 50/200 Death Cross!)
            # Compute causal RS line vs 20MA early-inflection flag directly here
            rs_below_ma20_early = False
            if spy_close_norm is not None:
                try:
                    c_rs_e = close.copy()
                    if getattr(c_rs_e.index, "tz", None) is not None:
                        c_rs_e.index = c_rs_e.index.tz_localize(None)
                    c_rs_e.index = pd.to_datetime(c_rs_e.index).normalize()
                    c_rs_e = c_rs_e[~c_rs_e.index.duplicated(keep="last")]
                    aligned_e = pd.concat([c_rs_e.rename("s"), spy_close_norm.rename("b")], axis=1).dropna()
                    if len(aligned_e) >= 25:
                        rsl_e = aligned_e["s"] / aligned_e["b"].replace(0, np.nan)
                        rs_below_ma20_early = bool(float(rsl_e.iloc[-1]) < float(rsl_e.rolling(20).mean().iloc[-1]))
                except Exception:
                    pass

            early_s3_hit = bool(
                sma50 >= sma200 * 0.98 and
                -28.0 <= pct_from_high <= -4.0 and
                sma50 * 0.88 <= cur_close < sma50 and
                ema10 < ema21 and
                ud_vol_ratio < 0.95 and
                (rs_below_ma20_early and rs_alpha < -2.0)
            )

            # Setup 3: Stage 4 Death Cross / Bearish MA Breakdown (catches megacaps like MU/GOOG)
            stage4_hit = bool(
                is_death_cross and cur_close < sma50 and cur_close < ema21 and
                ema10 < ema21 and ud_vol_ratio < 0.98 and rs_alpha < -2.0
            )

            if lsbf_hit or early_s3_hit or wedge_hit or stage4_hit:
                if lsbf_hit:
                    setup_code = "LSBF"
                    setup_label = "LSBF (50SMA 放量破位)"
                elif early_s3_hit:
                    setup_code = "EARLY_S3"
                    setup_label = "⚡ 早期轉弱 (Stage 3 領先)"
                elif wedge_hit:
                    setup_code = "WEDGE"
                    setup_label = "Wedging Up (阻力位反抽轉弱)"
                else:
                    setup_code = "STAGE4"
                    setup_label = "Stage 4 死亡交叉空頭"
                res_high_5d = safe_float(high.tail(5).max(), cur_close * 1.04)
                # Keep TRUE structural resistance stop (do NOT silently clip to +8% in mid-air!)
                short_stop = round(res_high_5d * 1.005, 2)
                short_stop_pct = round(((short_stop - cur_close) / cur_close) * 100.0, 2) if cur_close > 0 else 6.0
                wide_short_stop_warn = bool(short_stop_pct > 8.0)
                sup_60d = round(safe_float(low.tail(60).min(), cur_close * 0.85), 2)
                if sup_60d >= cur_close * 0.97:
                    sup_60d = round(cur_close * 0.88, 2)
                reward_pct = round(((cur_close - sup_60d) / cur_close) * 100.0, 2) if cur_close > 0 else 10.0
                rr_short = round(reward_pct / max(short_stop_pct, 0.5), 2)
                if 1.2 <= short_stop_pct <= 12.0:
                    short_cand = {
                        "ticker": sym,
                        "inSP500": bool(sym in sp500_set),
                        "inNDX100": bool(sym in ndx100_set),
                        "price": round(cur_close, 2),
                        "shortEntry": round(cur_close, 2),
                        "shortStop": short_stop,
                        "stopDistPct": short_stop_pct,
                        "wideShortStopWarning": wide_short_stop_warn,
                        "supportTarget": sup_60d,
                        "rewardRisk": rr_short,
                        "pctFromHigh": round(pct_from_high, 1),
                        "priorRunupPct": round((prior_runup - 1.0) * 100.0, 0),
                        "rsAlpha": round(rs_alpha, 1),
                        "rsBelowMa20": rs_below_ma20_early,
                        "udVolRatio": ud_vol_ratio,
                        "closingRange": round(closing_range * 100.0, 1),
                        "avgVol50M": round(avg_vol_50 / 1e6, 2),
                        "setupCode": setup_code,
                        "isEarlyStage3": bool(early_s3_hit),
                        "setupName": setup_label,
                        "shortScore": int(min(99, max(40, 62 + (16 if early_s3_hit else (15 if lsbf_hit else (12 if stage4_hit else 8))) + (10 if cur_close < sma200 else 0) + (8 if ud_vol_ratio < 0.85 else 0) + (6 if rr_short >= 2.0 else 0))))
                    }

    # ==================== LONG CANDIDATE EVALUATION ====================
    if avg_vol_50 < 50_000 and dollar_vol_50 < 5_000_000:
        return None, short_cand

    is_liquid_validator = bool(
        (sym in sp500_set) or (sym in ndx100_set) or
        (dollar_vol_50 >= 15_000_000) or (avg_vol_50 >= 400_000)
    )

    # Early fast-skip for non-liquid stocks below both SMA50 and EMA21
    if (cur_close < sma50 and cur_close < ema21) and not is_liquid_validator:
        return None, short_cand

    daily_range_pct_close = ((high - low) / close.replace(0, np.nan)) * 100.0
    daily_range_pct_low = ((high - low) / low.replace(0, np.nan)) * 100.0
    adr_pct = safe_float(daily_range_pct_close.tail(20).mean(), 0.0)
    vol_1w_pct = safe_float(daily_range_pct_low.tail(5).mean(), 0.0)
    vol_1m_pct = safe_float(daily_range_pct_low.tail(21).mean(), 0.0)
    perf_1w_pct = round(((cur_close / float(close.iloc[-6])) - 1.0) * 100.0, 2) if len(close) >= 6 else 0.0

    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs()
    ], axis=1).max(axis=1)
    atr10_pct = safe_float(tr.tail(10).mean() / cur_close, 0.02)
    atr40 = safe_float(tr.tail(40).mean(), cur_close * 0.03)
    atr50_pct = safe_float(tr.tail(50).mean() / cur_close, 0.02)
    contraction_ratio = atr10_pct / atr50_pct if atr50_pct > 0 else 1.0
    range_10d_pct = safe_float((high.tail(10).max() - low.tail(10).min()) / cur_close, 0.1)
    vdu_ratio = avg_vol_5 / avg_vol_50 if avg_vol_50 > 0 else 1.0

    # VPA Signal (Ch 4.4)
    if cur_vol <= avg_vol_50:
        vpa_signal = "Neutral"
    elif cur_close >= prev_close:
        vpa_signal = "Strong Bullish" if closing_range >= 0.667 else ("Bearish Supply" if closing_range <= 0.333 else "Bullish")
    else:
        vpa_signal = "Bullish Dip" if closing_range >= 0.667 else ("Distribution" if closing_range <= 0.333 else "Bearish")

    # Pocket Pivot Volume (PPV Lookback = 10 down-days, L074 Volume_Set)
    c_diff = close.diff()
    down_mask = (c_diff < 0)
    recent_down_vols = vol.iloc[:-1][down_mask.iloc[:-1]].tail(10)
    max_down_vol_10 = safe_float(recent_down_vols.max(), 0.0) if len(recent_down_vols) > 0 else 0.0
    is_pocket_pivot = bool(cur_close > prev_close and max_down_vol_10 > 0 and cur_vol > max_down_vol_10)

    ppv_count_10d = 0
    for k in range(-10, 0):
        ck = float(close.iloc[k])
        cp = float(close.iloc[k - 1])
        vk = float(vol.iloc[k])
        if ck > cp:
            prev_downs = vol.iloc[:len(vol) + k][down_mask.iloc[:len(vol) + k]].tail(10)
            if len(prev_downs) > 0 and vk > float(prev_downs.max()):
                ppv_count_10d += 1

    # VDU Orange Bar (Vol < 10D avg)
    is_vdu_orange = bool(cur_vol < avg_vol_10)
    vdu_days_5d = int((vol.tail(5) < avg_vol_10).sum())

    # MVP Green Dot (2026 QTS 4-Day Institutional Buying Signal)
    up_4d = sum(1 for k in range(-4, 0) if float(close.iloc[k]) > float(close.iloc[k - 1]))
    ret_4d_pct = ((cur_close / float(close.iloc[-5])) - 1.0) * 100.0 if len(close) >= 5 else 0.0
    avg_v4_now = safe_float(vol.tail(4).mean(), 0.0)
    avg_v4_prev = safe_float(vol.iloc[-8:-4].mean(), 0.0) if len(vol) >= 8 else avg_vol_50
    bull_vol_4d = 0
    for k in range(-4, 0):
        hk, lk, ck, cp = float(high.iloc[k]), float(low.iloc[k]), float(close.iloc[k]), float(close.iloc[k - 1])
        cr_k = (ck - lk) / (hk - lk) if hk > lk else 0.5
        if ck > cp and cr_k >= 0.50:
            bull_vol_4d += 1
    mvp_green_dot = bool(up_4d >= 3 and ret_4d_pct >= 6.0 and avg_v4_prev > 0 and avg_v4_now >= avg_v4_prev * 1.15 and bull_vol_4d >= 3)

    # Double Inside Bar (Ch 4.5 日內/日線 VCP 共振)
    double_inside_bar = bool(
        float(high.iloc[-2]) <= float(high.iloc[-3]) and float(low.iloc[-2]) >= float(low.iloc[-3]) and
        float(high.iloc[-1]) <= float(high.iloc[-2]) and float(low.iloc[-1]) >= float(low.iloc[-2])
    )

    # BGU (Ch 13.1: Gap >= 0.75 * ATR40 & Vol >= 1.5x VolSMA50 & Close > SMA50 & not extended prior day)
    gap_pct = ((cur_open / prev_close) - 1.0) * 100.0 if prev_close > 0 else 0.0
    is_bgu = bool(
        (cur_open >= prev_close + 0.75 * atr40) and
        (cur_vol >= avg_vol_50 * 1.50) and
        (cur_close > sma50) and
        (sma10_prev > 0 and abs(prev_close / sma10_prev - 1.0) <= 0.10) and
        (closing_range >= 0.45)
    )
    is_monster_gap = bool(gap_pct >= 20.0 and cur_vol >= avg_vol_50 * 3.0)

    # RS New High, RS New High Before Price (H•), & Relative Strength Indicator (RS Line vs SPX / NDX / SOXX)
    rs_new_high = False
    rs_before_price = False
    rs_3m_new_high = False
    rs_line_above_ma20 = False
    rs_spx_slope_20d = 0.0
    rs_vs_spx_3m = round((r3 - spy_ret_3m) * 100.0, 1)
    rs_vs_ndx_3m = round((r3 - ndx_ret_3m) * 100.0, 1)
    rs_vs_soxx_3m = round((r3 - soxx_ret_3m) * 100.0, 1)
    if spy_close_norm is not None and c_norm is not None:
        try:
            al_rs = pd.concat([c_norm.rename("s"), spy_close_norm.rename("m")], axis=1, sort=True).dropna()
            if len(al_rs) >= 65:
                rs_line = al_rs["s"] / al_rs["m"]
                rs_ma20 = safe_float(rs_line.rolling(20).mean().iloc[-1], 0.0)
                rs_now = safe_float(rs_line.iloc[-1], 0.0)
                rs_20_ago = safe_float(rs_line.iloc[-21], rs_now) if len(rs_line) >= 21 else rs_now
                if rs_ma20 > 0:
                    rs_line_above_ma20 = bool(rs_now >= rs_ma20)
                if rs_20_ago > 0:
                    rs_spx_slope_20d = round(((rs_now / rs_20_ago) - 1.0) * 100.0, 1)
                rs_63h = safe_float(rs_line.tail(63).max(), 0.0)
                if rs_63h > 0 and rs_now >= rs_63h * 0.985:
                    rs_3m_new_high = True
                if len(al_rs) >= 200:
                    rs_52h = float(rs_line.tail(252).max())
                    if rs_52h > 0 and rs_now >= rs_52h * 0.995:
                        rs_new_high = True
                        if cur_close < high_52w * 0.98:
                            rs_before_price = True
        except Exception:
            pass

    if rs_before_price:
        rs_trend_label = "⭐ RS 領先破頂 (H•)"
    elif rs_new_high:
        rs_trend_label = "🔥 RS 52週新高"
    elif rs_3m_new_high and rs_spx_slope_20d > 0:
        rs_trend_label = "📈 RS 3月新高加速"
    elif rs_line_above_ma20 and rs_spx_slope_20d >= 2.0:
        rs_trend_label = "⚡ RS 強勢跑贏大市"
    elif rs_line_above_ma20:
        rs_trend_label = "🟢 RS 站穩 20MA 上"
    else:
        rs_trend_label = "🟡 RS 整理蓄勢"

    dist_days_10d = 0
    for k in range(-10, 0):
        if float(close.iloc[k]) < float(close.iloc[k - 1]) and float(vol.iloc[k]) > avg_vol_50 * 1.15:
            dist_days_10d += 1

    rsi14, macd_bullish = compute_rsi_and_macd(close)

    # ==================== QTS 5 大選股框架技術面初篩 ====================
    # 1. TV-FACTOR (QTS Screener 1: >SMA200, >SMA50, >$1, 0-20% off 52W high, AvgVol60D>500K, Vol1M>3%)
    qts_factor_tech = bool(
        cur_close > sma200 and cur_close > sma50 and cur_close > 1.0 and
        pct_from_high >= -20.0 and avg_vol_60 >= 500_000 and vol_1m_pct > 3.0
    )
    # 2. DAILY-THEME (QTS Screener 2: >EMA21 & >SMA50, Vol1W>3.5%, DollarVol>$50M, ADR>4%)
    daily_theme_tech = bool(
        cur_close > ema21 and cur_close > sma50 and vol_1w_pct > 3.5 and
        max(dollar_vol_today, dollar_vol_50) >= 50_000_000 and adr_pct > 4.0
    )
    # 3. QTS-RS Leader (QTS Screener 3: >SMA50 & >SMA200, AvgVol60D>500K, DollarVol>$50M, ADR>4%)
    qts_rs_tech = bool(
        cur_close > sma50 and cur_close > sma200 and avg_vol_60 >= 500_000 and
        max(dollar_vol_today, dollar_vol_50) >= 50_000_000 and adr_pct > 4.0
    )
    # 4. PURE ALPHA (2025: >SMA21 & SMA50, AvgVol50>=50K, UD>=1.5; RS>=89 & A/D=A checked post-rank)
    pure_alpha_tech = bool(
        cur_close > sma21 and cur_close > sma50 and avg_vol_50 >= 50_000 and ud_vol_ratio >= 1.5
    )
    # 5. Minervini VCP (Stage 2: >50>150>200 & 150SMA rising + contraction)
    stage2_ok = bool(
        cur_close > sma50 and cur_close > sma150 and sma150 > sma200 and
        sma50 > sma150 and sma50 > sma200 and sma150_up and
        cur_close >= low_52w * 1.25 and pct_from_high >= -25.0
    )
    minervini_vcp_pass = bool(stage2_ok and contraction_ratio <= 0.90 and range_10d_pct <= 0.18 and rs_alpha > 0)

    # 6. J. Law M.E.T.A. + Relative Strength Indicator (強勢龍頭縮量回調 10/20EMA 或 放量收復 50SMA/突破 — 不受 VCP 縮波及 8% 硬止蝕攔截)
    high_20d = safe_float(high.tail(20).max(), cur_close)
    near_10_20_ema = bool(
        (ema10 > 0 and abs(cur_low - ema10) / ema10 <= 0.035) or
        (ema20 > 0 and abs(cur_low - ema20) / ema20 <= 0.035)
    )
    meta_pullback_hit = bool(
        cur_close > sma50 and cur_close > sma200 and
        high_20d >= high_52w * 0.88 and
        near_10_20_ema and cur_close >= ema20 * 0.975 and
        (cur_vol <= avg_vol_50 * 1.10 or vdu_ratio <= 0.95)
    )
    meta_reclaim_or_bo = bool(
        cur_close > sma50 and cur_close > sma200 and
        rs_line_above_ma20 and closing_range >= 0.50 and
        (
            (prev_close <= sma50 * 1.025 and cur_vol >= avg_vol_50 * 1.10) or
            (cur_close >= high_20d * 0.985 and cur_vol >= avg_vol_50 * 1.15)
        )
    )
    meta_rs_tech = bool(
        max(dollar_vol_today, dollar_vol_50) >= 20_000_000 and
        avg_vol_50 >= 250_000 and
        (rs_line_above_ma20 or rs_3m_new_high or rs_spx_slope_20d >= 2.0) and
        (meta_pullback_hit or meta_reclaim_or_bo)
    )

    low_40d_early = safe_float(low.tail(40).min(), cur_close)
    surge_40d_early = (high_52w / low_40d_early - 1.0) if low_40d_early > 0 else 0.0
    dist_high_early = abs(pct_from_high)
    dist_ema21_early = ((cur_close - ema21) / ema21) * 100.0 if ema21 > 0 else 0.0

    pat_info = analyze_canonical_base_pattern(
        high=high, low=low, close=close, vol=vol,
        cur_close=cur_close, cur_vol=cur_vol, avg_vol_50=avg_vol_50,
        closing_range=closing_range, vdu_ratio=vdu_ratio,
        is_pocket_pivot=is_pocket_pivot, is_bgu=is_bgu, is_monster_gap=is_monster_gap,
        double_inside_bar=double_inside_bar, surge_40d=surge_40d_early,
        dist_high_pct=dist_high_early, contraction_ratio=contraction_ratio,
        range_10d_pct=range_10d_pct, dist_ema21=dist_ema21_early,
        ema10=ema10, ema21=ema21, sma50=sma50,
    )

    pivot_price = pat_info["pivotPrice"]
    base_high_price = pat_info["baseHigh"]
    dist_to_pivot_pct = round(((pivot_price / cur_close) - 1.0) * 100.0, 2) if cur_close > 0 else 0.0
    stop_loss = pat_info["stopLoss"]
    stop_dist_pct = round(((pivot_price - stop_loss) / pivot_price) * 100.0, 2) if pivot_price > 0 else 5.0
    # Volatility-normalized 1.8x ADR stop anchored to STRUCTURAL PIVOT
    adr_stop_pct = round(min(14.0, max(5.0, adr_pct * 1.8)), 1)
    adr_stop_loss = round(pivot_price * (1.0 - adr_stop_pct / 100.0), 2)
    spot_adr_stop_loss = round(cur_close * (1.0 - adr_stop_pct / 100.0), 2)
    wide_stop_warning = bool(stop_dist_pct > 8.0)

    # Pass 2 Verified Leak-Free Signal: EOD Volume-Confirmed Breakout (anchored to structural Pivot!)
    eod_vol_breakout = bool(
        pat_info["volumeState"] == "BREAKOUT_CONFIRMED" or (
            cur_close >= pivot_price * 0.995 and
            cur_vol >= avg_vol_50 * 1.15 and
            closing_range >= 0.50
        )
    )

    # Store compact diagnostic snapshot for Single-Stock Framework Validator (covers ALL liquid US stocks, including Stage 3/4!)
    if is_liquid_validator and "validatorRaw" in b_acc:
        b_acc["validatorRaw"][sym] = {
            "p": round(cur_close, 2),
            "e10": round(ema10, 2),
            "e20": round(ema20, 2),
            "e21": round(ema21, 2),
            "s50": round(sma50, 2),
            "s150": round(sma150, 2),
            "s200": round(sma200, 2),
            "h52": round(pct_from_high, 1),
            "adr": round(adr_pct, 2),
            "vm": round(cur_vol / max(1.0, avg_vol_50), 2),
            "cr": round(closing_range * 100.0, 1),
            "ud": ud_vol_ratio,
            "ct": round(contraction_ratio, 2),
            "r10": round(range_10d_pct * 100.0, 1),
            "vdu": round(vdu_ratio, 2),
            "dv": round(max(dollar_vol_today, dollar_vol_50) / 1e6, 1),
            "av": round(avg_vol_50 / 1e6, 2),
            "piv": pivot_price,
            "sl": stop_loss,
            "slp": stop_dist_pct,
            "asl": adr_stop_loss,
            "aslp": adr_stop_pct,
            "slp20": rs_spx_slope_20d,
            "vsS": rs_vs_spx_3m,
            "vsN": rs_vs_ndx_3m,
            "vsX": rs_vs_soxx_3m,
            "ra": 1 if rs_line_above_ma20 else 0,
            "r3h": 1 if rs_3m_new_high else 0,
            "ebo": 1 if eod_vol_breakout else 0,
            "s2": 1 if stage2_ok else 0,
            "mpb": 1 if meta_pullback_hit else 0,
            "mbo": 1 if meta_reclaim_or_bo else 0,
            "ft": 1 if qts_factor_tech else 0,
            "dt": 1 if daily_theme_tech else 0,
            "rt": 1 if qts_rs_tech else 0,
            "pt": 1 if pure_alpha_tech else 0,
            "vt": 1 if minervini_vcp_pass else 0,
            "mt": 1 if meta_rs_tech else 0,
            "sp": 1 if sym in sp500_set else 0,
            "nq": 1 if sym in ndx100_set else 0,
        }

    if cur_close < sma50 and cur_close < ema21:
        return None, short_cand

    if not (qts_factor_tech or daily_theme_tech or qts_rs_tech or pure_alpha_tech or minervini_vcp_pass or meta_rs_tech or is_bgu or is_monster_gap):
        return None, short_cand

    low_40d = safe_float(low.tail(40).min(), cur_close)
    surge_40d = (high_52w / low_40d - 1.0) if low_40d > 0 else 0.0
    dist_high_pct = abs(pct_from_high)
    dist_ema21 = ((cur_close - ema21) / ema21) * 100.0 if ema21 > 0 else 0.0
    ema10_adr_mult = round(((cur_close - ema10) / (cur_close * max(adr_pct, 0.5) / 100.0)), 2) if cur_close > 0 else 0.0
    extended_flag = bool((cur_close > pivot_price * 1.05) or (ema10_adr_mult >= 2.5))
    low_risk_entry = bool((ema10 >= stop_loss) and (3.0 <= stop_dist_pct <= 8.0) and not extended_flag)

    pyramiding = {
        "b1Low": pivot_price,
        "b1High": round(pivot_price * 1.01, 2),
        "b2Low": round(pivot_price * 1.02, 2),
        "b2High": round(pivot_price * 1.025, 2),
        "b3Low": round(pivot_price * 1.04, 2),
        "b3High": round(pivot_price * 1.05, 2)
    }

    is_cwh = pat_info["isCwh"]
    if pat_info["patternName"]:
        pattern_name = pat_info["patternName"]
        buy_reason = pat_info["patternDetail"] or f"{pattern_name}，結構 Pivot ${pivot_price}，{pat_info['volumeStateLabel']}（3D量 {pat_info['vol3dRatio']}x）。"
    elif meta_rs_tech and meta_pullback_hit:
        pattern_name = "M.E.T.A. 10/20EMA Pullback"
        buy_reason = f"強勢領袖縮量回調至 10/20EMA 支撐（{rs_trend_label}，20D RS斜率 {rs_spx_slope_20d:+.1f}%），結構 Pivot ${pivot_price}。"
    elif meta_rs_tech and meta_reclaim_or_bo:
        pattern_name = "M.E.T.A. RS Breakout/Reclaim"
        buy_reason = f"強勢領袖放量收復均線/突破（Vol {round(cur_vol / max(1, avg_vol_50), 2)}x，{rs_trend_label}，vs SPX 3M {rs_vs_spx_3m:+.1f}%）。"
    else:
        pattern_name = "RS Leader Trend Base"
        buy_reason = f"處於多頭排列，相對大市超額強度 RS Alpha {round(rs_alpha, 1):+.1f}，距 52 週新高 {round(dist_high_pct, 1)}%。"

    minervini_score = int(max(10, min(100,
        42 + (20 if stage2_ok else 0) +
        (15 if contraction_ratio <= 0.65 else (8 if contraction_ratio <= 0.82 else 0)) +
        (10 if (vdu_ratio <= 0.75 or is_vdu_orange) else 0) +
        (8 if (is_pocket_pivot or mvp_green_dot) else 0) +
        (5 if double_inside_bar else 0)
    )))
    minervini_note = f"Stage2={'通過' if stage2_ok else '部分'} | 收縮比 {round(contraction_ratio, 2)}x | 量比 {round(vdu_ratio, 2)}x | VPA={vpa_signal}" + (" | 🟢MVP" if mvp_green_dot else "") + (" | 🔵PPV" if is_pocket_pivot else "") + (" | 🟠VDU" if is_vdu_orange else "") + "。"

    oneil_score = int(max(10, min(100,
        42 + (15 if dist_high_pct <= 10 else (8 if dist_high_pct <= 20 else 0)) +
        (15 if rs_alpha >= 15 else (8 if rs_alpha > 0 else 0)) +
        (13 if ud_vol_ratio >= 1.4 else (8 if ud_vol_ratio >= 1.1 else 0)) +
        (10 if (is_cwh or surge_40d >= 0.40 or is_bgu) else 0) +
        (5 if rs_before_price else 0)
    )))
    oneil_note = f"距52週新高 -{round(dist_high_pct, 1)}% | RS Alpha {round(rs_alpha, 1):+.1f} | U/D量比 {ud_vol_ratio}x | 形態：{pattern_name}" + (" | ⭐RS領先破頂(H•)" if rs_before_price else "") + "。"

    is_true_leader = bool(
        rs_before_price or
        (rs_3m_new_high and rs_vs_spx_3m >= 15.0) or
        (rs_line_above_ma20 and rs_spx_slope_20d >= 4.0 and rs_vs_spx_3m >= 20.0)
    )
    long_cand = {
        "price": round(cur_close, 2),
        "pivotPrice": pivot_price,
        "baseHigh": base_high_price,
        "distToPivotPct": dist_to_pivot_pct,
        "patternCode": pat_info["patternCode"],
        "patternStage": pat_info["patternStage"],
        "patternStageLabel": pat_info["patternStageLabel"],
        "earlyFormingNote": pat_info["earlyFormingNote"],
        "isTrueLeader": is_true_leader,
        "vcpWaves": pat_info["vcpWaves"],
        "vcpWaveText": pat_info["vcpWaveText"],
        "tightPocketPct": pat_info["tightPocketPct"],
        "volumeState": pat_info["volumeState"],
        "volumeStateLabel": pat_info["volumeStateLabel"],
        "vpaAction": pat_info["vpaAction"],
        "vpaActionLabel": pat_info["vpaActionLabel"],
        "trendlineSignal": pat_info["trendlineSignal"],
        "vol3dRatio": pat_info["vol3dRatio"],
        "stopLoss": stop_loss,
        "stopDistPct": stop_dist_pct,
        "adrStopLoss": adr_stop_loss,
        "spotAdrStopLoss": spot_adr_stop_loss,
        "adrStopPct": adr_stop_pct,
        "wideStopWarning": wide_stop_warning,
        "eodVolBreakout": eod_vol_breakout,
        "volMult50": round(cur_vol / max(1.0, avg_vol_50), 2),
        "rsSpxSlope20d": rs_spx_slope_20d,
        "rsVsSpx3m": rs_vs_spx_3m,
        "rsVsNdx3m": rs_vs_ndx_3m,
        "rsVsSoxx3m": rs_vs_soxx_3m,
        "rsLineAboveMa20": rs_line_above_ma20,
        "rs3mNewHigh": rs_3m_new_high,
        "rsTrendLabel": rs_trend_label,
        "metaRsTech": meta_rs_tech,
        "metaSetupSubType": ("Pullback 10/20EMA" if meta_pullback_hit else ("RS Reclaim/BO" if meta_reclaim_or_bo else "")),
        "pctFromHigh": round(pct_from_high, 1),
        "distEma21Pct": round(dist_ema21, 1),
        "ema10AdrMult": ema10_adr_mult,
        "extendedFlag": extended_flag,
        "lowRiskEntry": low_risk_entry,
        "pyramiding": pyramiding,
        "adrPct": round(adr_pct, 2),
        "vol1wPct": round(vol_1w_pct, 2),
        "vol1mPct": round(vol_1m_pct, 2),
        "perf1wPct": perf_1w_pct,
        "contractionRatio": round(contraction_ratio, 2),
        "vduRatio": round(vdu_ratio, 2),
        "udVolRatio": ud_vol_ratio,
        "closingRange": round(closing_range * 100.0, 1),
        "vpaSignal": vpa_signal,
        "isPocketPivot": is_pocket_pivot,
        "ppvCount10d": ppv_count_10d,
        "isVduOrange": is_vdu_orange,
        "vduDays5d": vdu_days_5d,
        "mvpGreenDot": mvp_green_dot,
        "doubleInsideBar": double_inside_bar,
        "isBgu": is_bgu,
        "isMonsterGap": is_monster_gap,
        "rsNewHigh": rs_new_high,
        "rsNewHighBeforePrice": rs_before_price,
        "distDays10d": int(dist_days_10d),
        "rsi14": rsi14,
        "macdBullish": macd_bullish,
        "rsAlpha": round(rs_alpha, 1),
        "vcpScore": minervini_score,
        "qtsFactorTech": qts_factor_tech,
        "dailyThemeTech": daily_theme_tech,
        "qtsRsTech": qts_rs_tech,
        "pureAlphaTech": pure_alpha_tech,
        "passMinerviniVcp": minervini_vcp_pass,
        "patternName": pattern_name,
        "buyReason": buy_reason,
        "minerviniScore": minervini_score,
        "minerviniNote": minervini_note,
        "oneilScore": oneil_score,
        "oneilNote": oneil_note
    }
    return long_cand, short_cand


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
            href = a["href"]
            if "f=sec_" in href and "sector" not in out:
                sec = normalize_sector(a.get_text(strip=True))
                if sec != "Other":
                    out["sector"] = sec
            elif "f=ind_" in href and "industry" not in out:
                ind_txt = a.get_text(strip=True)
                if ind_txt:
                    out["industry"] = ind_txt

        cells = [td.get_text(" ", strip=True) for td in soup.select("table.snapshot-table2 td")]
        kv = {}
        for i in range(0, len(cells) - 1, 2):
            kv[cells[i]] = cells[i + 1]

        mc_b = _parse_finviz_cap_b(kv.get("Market Cap"))
        if mc_b is not None:
            out["marketCapB"] = mc_b

        for fv_key, dst_key in [
            ("EPS Q/Q", "epsGrowthYoY"),
            ("Sales Q/Q", "revGrowthYoY"),
            ("ROE", "roePct"),
            ("Inst Own", "instOwnPct"),
            ("EPS past 5Y", "epsPast5Y"),
            ("EPS this Y", "epsThisY"),
            ("EPS next Y", "epsNextY"),
            ("Sales past 5Y", "salesPast5Y"),
            ("Profit Margin", "profitMarginPct"),
            ("Dividend %", "divYieldPct"),
        ]:
            pv = _parse_finviz_pct(kv.get(fv_key))
            if pv is not None:
                out[dst_key] = pv

        if "divYieldPct" not in out and kv.get("Dividend TTM"):
            m_div = kv.get("Dividend TTM")
            if "(" in m_div and "%" in m_div:
                out["divYieldPct"] = _parse_finviz_pct(m_div.split("(")[-1].replace(")", ""))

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


def fetch_fundamentals_and_earnings(ticker, session=None, meta_fallback=None):
    fb = meta_fallback or {}
    info_data = {
        "companyName": fb.get("companyName") or ticker,
        "sector": normalize_sector(fb.get("sector")),
        "industry": fb.get("industry") or "",
        "marketCapB": fb.get("marketCapB"),
        "epsGrowthYoY": None,
        "revGrowthYoY": None,
        "epsPast5Y": None,
        "epsThisY": None,
        "epsNextY": None,
        "salesPast5Y": None,
        "profitMarginPct": None,
        "instOwnPct": None,
        "divYieldPct": None,
        "roePct": None,
        "debtToEquity": None,
        "daysToEarnings": None,
        "nextEarningsDate": None,
        "earningsSafe": True,
        "_sourceOk": False
    }
    fv = fetch_finviz_fundamentals(ticker, session=session)
    if isinstance(fv, dict) and fv:
        info_data["_sourceOk"] = True
        for k, v in fv.items():
            if v is not None:
                info_data[k] = v
    return info_data


def build_7_agent_committee_audit(merged, macro, sector_quad_map):
    eps = merged["epsGrowthYoY"]
    rev = merged["revGrowthYoY"]
    roe = merged["roePct"]
    dte = merged["debtToEquity"]
    inst = merged.get("instOwnPct")
    pm = merged.get("profitMarginPct")

    acc_score = 48
    if eps is not None:
        acc_score += 20 if eps >= 25 else (10 if eps > 0 else -15)
    if rev is not None:
        acc_score += 15 if rev >= 15 else (8 if rev > 0 else -10)
    if roe is not None and roe >= 15:
        acc_score += 8
    if inst is not None and inst >= 20:
        acc_score += 7
    if pm is not None and pm >= 10:
        acc_score += 5
    if dte is not None and dte > 200:
        acc_score -= 10
    acc_score = int(max(10, min(100, acc_score)))

    eps_s = f"{eps:+.1f}%" if eps is not None else "N/A"
    rev_s = f"{rev:+.1f}%" if rev is not None else "N/A"
    roe_s = f"{roe:.1f}%" if roe is not None else "N/A"
    inst_s = f"{inst:.0f}%" if inst is not None else "N/A"
    pm_s = f"{pm:.1f}%" if pm is not None else "N/A"
    accountant_note = f"季EPS {eps_s} | 季營收 {rev_s} | 淨利率 {pm_s} | ROE {roe_s} | 機構持股 {inst_s}。"

    stop_pct = merged["stopDistPct"]
    earn_safe = merged["earningsSafe"]
    days_earn = merged["daysToEarnings"]
    qt_light = (macro.get("qtLight") or {}).get("light", "YELLOW")

    # 風控審計：保留 8% 風險提醒，但【不再將 SL > 8% 當作硬性 VETO 門檻去封殺潛力高波幅龍頭！】
    cro_score = 92
    risk_flags = []
    if not earn_safe:
        cro_score -= 45
        risk_flags.append(f"距業績僅 {days_earn} 日（跳空紅線）")
    if stop_pct > 12.0:
        cro_score -= 20
        risk_flags.append(f"⚠️ 結構止蝕 {stop_pct}% > 12%（高波幅風險提醒：建議按風險縮細倉位，或參考 1.8×ADR 止蝕 ${merged.get('adrStopLoss')} / -{merged.get('adrStopPct')}%）")
    elif stop_pct > 8.0:
        cro_score -= 10
        risk_flags.append(f"⚠️ 結構止蝕 {stop_pct}% > 8%（風險提醒：未攔截推薦，可自行微調止蝕或減半倉控風險，1.8×ADR 參考 ${merged.get('adrStopLoss')} / -{merged.get('adrStopPct')}%）")
    elif stop_pct > 6.5:
        cro_score -= 6
        risk_flags.append(f"Initial SL {stop_pct}% 略闊（QTS 最佳 4.5–6.5%）")
    elif stop_pct < 3.0:
        cro_score -= 10
        risk_flags.append(f"Initial SL {stop_pct}% 過窄（<3% 易遭日線噪音震走）")
    if merged.get("extendedFlag"):
        cro_score -= 15
        risk_flags.append(f"已延伸（>Pivot+5% 或 10EMA ADR {merged.get('ema10AdrMult')}x），嚴禁追高")
    cro_score = int(max(10, min(100, cro_score)))
    sl_tag = "最佳區間" if 4.5 <= stop_pct <= 6.5 else ("⚠️ 偏闊(>8%提醒)" if stop_pct > 8.0 else "合規")
    cro_note = f"SL {stop_pct}% ({sl_tag}) | 1.8×ADR參考 -{merged.get('adrStopPct', stop_pct)}% | {'✓ 業績安全' if earn_safe else f'⚠️ {days_earn}日內業績'}。" + ("風控通過。" if not risk_flags else "注意：" + "；".join(risk_flags))

    doubts = []
    sec_name = merged.get("sector", "Unknown")
    sec_quad = sector_quad_map.get(sec_name, "Neutral")
    rs_rating = merged.get("rsRating", 50)
    group_cnt = merged.get("groupPeerCount", 1)

    if sec_quad in ("Weakening", "Lagging") and rs_rating <= 90:
        doubts.append(f"所屬板塊 ({sec_name}) 處於「{sec_quad}」象限且 RS {rs_rating} 未達 >90 破例門檻")
    if group_cnt <= 1:
        doubts.append("屬「單飛股 (Lone Move)」缺少同行業板塊同伴共振")
    if merged.get("distDays10d", 0) >= 2:
        doubts.append(f"近 10 日出現 {merged['distDays10d']} 日放量下跌派貨日（Distribution）")
    if merged.get("extendedFlag") or merged.get("ema10AdrMult", 0) >= 2.2:
        doubts.append(f"短線偏離 10EMA ({merged.get('ema10AdrMult')}x ADR)，切忌追高，宜等回踩或新月台")
    if stop_pct < 3.0:
        doubts.append(f"止蝕僅 {stop_pct}% (<3%)，正常日內波幅易觸發 Death by Thousand Cuts")
    if merged.get("vduRatio", 1.0) > 0.95 and not merged.get("isVduOrange"):
        doubts.append(f"成交量比 {merged['vduRatio']}x 偏高，尚未出現 VDU 縮量乾涸")
    if eps is not None and rev is not None and eps > 15 and rev <= 3:
        doubts.append(f"EPS 升但營收僅 {rev:+.1f}%，留意盈利增長持續性")
    if qt_light == "RED" or macro.get("healthScore", 70) < 45:
        doubts.append(f"QT 操盤燈號為 {qt_light}（Macro {macro.get('healthScore')}分），只宜 QP/HP 極輕倉並用 De-Risk 鎖利")
    if not doubts:
        doubts.append(f"突破 ${merged['pivotPrice']} 當日須監察 5m Flow Vol ≥ 1.5x 或日線成交量高於 50D 均量，防無量假突破。")

    if len(doubts) >= 3:
        skeptic_risk_level = "HIGH"
    elif len(doubts) == 2:
        skeptic_risk_level = "MEDIUM"
    else:
        skeptic_risk_level = "LOW"

    devils_advocate_summary = "；".join(doubts[:3]) + "。"

    # Boost O'Neil score with true 1-99 RS Rating & Group Move
    oneil_adj = int(min(100, merged["oneilScore"] + (8 if rs_rating >= 90 else (4 if rs_rating >= 80 else -8)) + (4 if group_cnt >= 2 else 0)))

    composite_score = int(round(
        macro["healthScore"] * 0.15 +
        acc_score * 0.20 +
        merged["minerviniScore"] * 0.25 +
        oneil_adj * 0.20 +
        cro_score * 0.20
    ))

    wide_sl_suffix = f"（⚠️ 止蝕 {stop_pct}% > 8%，建議縮倉控風險或自調止蝕）" if stop_pct > 8.0 else ""
    if not earn_safe:
        pm_verdict = "VETO"
        pm_verdict_label = "⚠️ 業績紅線 (謹慎)"
        pm_sizing = "建議 0% (14日內業績跳空風險)"
        pm_memo = f"【PM 參考建議：避開業績跳空】距業績公佈僅 {days_earn} 日，等業績後消化再部署（最終決定權歸你）。"
    elif qt_light == "RED" or macro["regime"] == "BEARISH_STRESS":
        pm_verdict = "CONDITIONAL"
        pm_verdict_label = "⚡ 紅燈試水溫 (QP/HP)" + (" ⚠️闊SL" if stop_pct > 8.0 else "")
        pm_sizing = "建議 QP 0.25% – HP 0.5%" + (" (按SL等比縮倉)" if stop_pct > 8.0 else " (SDD ≤ -2%)")
        pm_memo = f"【PM 參考建議：紅燈輕倉試探】綜合 {composite_score} 分 | RS {rs_rating}，但 QT 紅燈只宜 QP/HP 極輕倉{wide_sl_suffix}。"
    elif (merged["matchCount"] >= 3 or (merged.get("passMetaRs") and rs_rating >= 90)) and composite_score >= 74 and rs_rating >= 80 and skeptic_risk_level != "HIGH":
        pm_verdict = "APPROVE"
        pm_verdict_label = "✅ 強烈推薦 (FP 1.0%)" if stop_pct <= 8.0 else "✅ 強勢推薦 (⚠️闊SL自調倉)"
        pm_sizing = "建議 FP 1.0% (B1 50% → B2 25% → B3 25%)" if stop_pct <= 8.0 else f"建議按風險縮倉 (0.5–1.0% ROC • SL {stop_pct}% 偏闊)"
        pm_memo = f"【PM 參考建議：重點關注】綜合 {composite_score} 分 | RS {rs_rating} ({merged.get('rsTrendLabel', '')})，多框架/強勢領袖共振{wide_sl_suffix}。"
    elif composite_score >= 62:
        pm_verdict = "CONDITIONAL"
        pm_verdict_label = "⚡ 建議半倉起步 (HP 0.5%)" + (" ⚠️闊SL" if stop_pct > 8.0 else "")
        pm_sizing = "建議 HP 0.5% (見進度加 B2/B3)" if stop_pct <= 8.0 else f"建議 HP 0.5% 縮倉 (SL {stop_pct}% >8% 留意風險)"
        pm_memo = f"【PM 參考建議：分批試探】綜合 {composite_score} 分 | RS {rs_rating}，具備動能潛力{wide_sl_suffix}，魔鬼代言人提出 {len(doubts)} 項留意位。"
    else:
        pm_verdict = "VETO"
        pm_verdict_label = "⏸ 建議觀察 (等待收斂)"
        pm_sizing = "建議先列入觀察名單"
        pm_memo = f"【PM 參考建議：繼續觀察】綜合 {composite_score} 分，建議待更緊湊 VCP / 量價確認或更高 RS 確認。"

    return {
        "sectorQuadrant": sec_quad,
        "committee": {
            "macroScore": int(macro["healthScore"]),
            "accountantScore": acc_score,
            "accountantNote": accountant_note,
            "minerviniScore": int(merged["minerviniScore"]),
            "minerviniNote": merged["minerviniNote"],
            "oneilScore": oneil_adj,
            "oneilNote": f"RS Rating {rs_rating}/99 | " + merged["oneilNote"],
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


def compute_percentile_map(raw_dict):
    if not raw_dict:
        return {}
    items = sorted(raw_dict.items(), key=lambda x: x[1])
    n = len(items)
    if n == 1:
        return {items[0][0]: 99}
    return {sym: max(1, min(99, int(round(((idx) / (n - 1)) * 98.0 + 1.0)))) for idx, (sym, _) in enumerate(items)}


def grade_from_pct(pct):
    if pct >= 80:
        return "A"
    if pct >= 60:
        return "B"
    if pct >= 40:
        return "C"
    if pct >= 20:
        return "D"
    return "E"


def run_screener():
    print("=== Top-Down QTS 5M + 7-Agent Investment Committee & Multi-Timeframe Screener ===")
    etf_rotation = analyze_etf_rotation_mtf()
    sector_quad_map = {}
    for e in etf_rotation:
        if e["group"] == "Sector":
            for s in e["sectors"]:
                sector_quad_map[s] = e["quadrant"]

    all_tickers, sp500_set, ndx100_set, stock_meta = get_us_universe_with_index_tags()
    print(f"[INFO] 原始全美普通股數量: {len(all_tickers)} 隻")

    spy_ret_3m, spy_ret_6m, ndx_ret_3m, soxx_ret_3m = 0.05, 0.10, 0.05, 0.05
    hist_index = None
    hist_dates = []
    spy_close_norm = None
    try:
        bench_df = yf.download(["SPY", "QQQ", "SOXX"], period="1y", interval="1d", group_by="ticker", progress=False, auto_adjust=True)
        spy_close = extract_series(extract_ticker_df(bench_df, "SPY", False), "Close")
        qqq_close = extract_series(extract_ticker_df(bench_df, "QQQ", False), "Close")
        soxx_close = extract_series(extract_ticker_df(bench_df, "SOXX", False), "Close")
        if len(spy_close) >= 127:
            spy_ret_3m = (float(spy_close.iloc[-1]) / float(spy_close.iloc[-63])) - 1.0
            spy_ret_6m = (float(spy_close.iloc[-1]) / float(spy_close.iloc[-126])) - 1.0
        if len(qqq_close) >= 64:
            ndx_ret_3m = (float(qqq_close.iloc[-1]) / float(qqq_close.iloc[-63])) - 1.0
        if len(soxx_close) >= 64:
            soxx_ret_3m = (float(soxx_close.iloc[-1]) / float(soxx_close.iloc[-63])) - 1.0
        if len(spy_close) >= 30:
            spy_close_norm = spy_close.copy()
            if getattr(spy_close_norm.index, "tz", None) is not None:
                spy_close_norm.index = spy_close_norm.index.tz_localize(None)
            spy_close_norm.index = pd.to_datetime(spy_close_norm.index).normalize()
            spy_close_norm = spy_close_norm[~spy_close_norm.index.duplicated(keep="last")]
            hist_index = spy_close_norm.index[-30:]
            hist_dates = [d.strftime("%Y-%m-%d") for d in hist_index]
    except Exception:
        pass

    h_len = len(hist_dates)
    b_acc = {
        "validTotal": 0, "uniNewHighs": 0, "uniNewLows": 0,
        "spxTotal": 0, "spx20": 0, "spx50": 0, "spx200": 0,
        "ndxTotal": 0, "ndx20": 0, "ndx50": 0, "ndx200": 0,
        "latestPrices": {},
        "validatorRaw": {},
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
    short_raw = []
    universe_rs_raw = {}
    universe_ad_raw = {}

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
                res, s_res = evaluate_stock_and_collect_breadth(
                    sub_df, sym, sp500_set, ndx100_set, spy_ret_3m, spy_ret_6m,
                    spy_close_norm, b_acc, universe_rs_raw, universe_ad_raw,
                    ndx_ret_3m=ndx_ret_3m, soxx_ret_3m=soxx_ret_3m
                )
                if res:
                    candidates.append({
                        "ticker": sym,
                        "inSP500": bool(sym in sp500_set),
                        "inNDX100": bool(sym in ndx100_set),
                        **res
                    })
                if s_res:
                    short_raw.append(s_res)
            except Exception:
                continue
        time.sleep(0.30)

    # Compute true 1–99 cross-sectional RS Rating & A–E A/D Rating across ALL scanned US stocks
    rs_rating_map = compute_percentile_map(universe_rs_raw)
    ad_pct_map = compute_percentile_map(universe_ad_raw)
    print(f"[INFO] 完成全市場 RS Rating 百分位排名: {len(rs_rating_map)} 隻 | 初篩做多 {len(candidates)} 隻 | 初篩沽空 {len(short_raw)} 隻")

    # Apply RS Rating & A/D Rating to Long Candidates before ranking
    filtered_longs = []
    for c in candidates:
        sym = c["ticker"]
        rs_r = rs_rating_map.get(sym, 50)
        ad_g = grade_from_pct(ad_pct_map.get(sym, 50))
        c["rsRating"] = rs_r
        c["adProxy"] = ad_g

        # Exact QTS RS>=80 / Pure Alpha RS>=89 + A/D=A / J. Law M.E.T.A. RS>=85 gating
        pass_rs_tech = bool(c["qtsRsTech"] and rs_r >= 80)
        pass_pa_tech = bool(c["pureAlphaTech"] and rs_r >= 89 and ad_g == "A")
        pass_vcp_tech = bool(c["passMinerviniVcp"] and rs_r >= 75)
        pass_dt_tech = bool(c["dailyThemeTech"] and rs_r >= 75)
        pass_fac_tech = bool(c["qtsFactorTech"] and rs_r >= 75)
        pass_meta_rs = bool(c.get("metaRsTech") and (rs_r >= 85 or (c.get("rs3mNewHigh") and c.get("rsSpxSlope20d", 0) >= 3.0)))

        if not (pass_fac_tech or pass_dt_tech or pass_rs_tech or pass_pa_tech or pass_vcp_tech or pass_meta_rs or ((c["isBgu"] or c["isMonsterGap"]) and rs_r >= 70)):
            continue

        c["_passFacTech"] = pass_fac_tech
        c["_passDtTech"] = pass_dt_tech
        c["_passRsTech"] = pass_rs_tech
        c["_passPaTech"] = pass_pa_tech
        c["_passVcpTech"] = pass_vcp_tech
        c["_passMetaRs"] = pass_meta_rs
        c["_techHits"] = int(pass_fac_tech) + int(pass_dt_tech) + int(pass_rs_tech) + int(pass_pa_tech) + int(pass_vcp_tech) + int(pass_meta_rs)
        c["_signalBonus"] = (12 if c["rsNewHighBeforePrice"] else 0) + (10 if c["mvpGreenDot"] else 0) + (10 if c.get("eodVolBreakout") else 0) + (8 if pass_meta_rs else 0) + (8 if c["isPocketPivot"] else 0) + (8 if c["isBgu"] or c["isMonsterGap"] else 0) + (6 if c["lowRiskEntry"] else 0)
        filtered_longs.append(c)

    env_stats = {
        "longCandidateCount": len(filtered_longs),
        "mvpCount": sum(1 for x in filtered_longs if x["mvpGreenDot"]),
        "rsBeforePriceCount": sum(1 for x in filtered_longs if x["rsNewHighBeforePrice"])
    }

    spx_t = max(1, b_acc["spxTotal"])
    ndx_t = max(1, b_acc["ndxTotal"])
    spx50_hist = [round((int(a) / max(1, int(t))) * 100.0, 1) for a, t in zip(b_acc["spx50Arr"], b_acc["spxTotalArr"])] if h_len > 0 else []
    ndx50_hist = [round((int(a) / max(1, int(t))) * 100.0, 1) for a, t in zip(b_acc["ndx50Arr"], b_acc["ndxTotalArr"])] if h_len > 0 else []
    nhnl_hist = [int(nh - nl) for nh, nl in zip(b_acc["uniNhArr"], b_acc["uniNlArr"])] if h_len > 0 else []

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

    macro = build_macro_and_breadth_report(breadth_stats, etf_rotation, env_stats=env_stats)
    ql = macro["qtLight"]
    print(f"[MACRO HEALTH] {macro['healthScore']}/100 | QT燈號: {ql['totalScore']}/12 ({ql['label']}) | SPX DD(25d)={ql['spxDd25']} QQQ DD(25d)={ql['qqqDd25']}")

    filtered_longs.sort(
        key=lambda x: (x["_techHits"], x["rsRating"], x["_signalBonus"], x["minerviniScore"], x["rsAlpha"]),
        reverse=True
    )

    # Ensure top M.E.T.A. + RS leaders (incl. high-ADR RS>=90 stocks) are always represented in the top enriched pool!
    top_pool = filtered_longs[:65]
    seen_syms = {x["ticker"] for x in top_pool}
    meta_extras = [x for x in filtered_longs[65:] if x.get("_passMetaRs") and x["rsRating"] >= 88]
    meta_extras.sort(key=lambda x: (x["rsRating"], x.get("rsSpxSlope20d", 0), x["rsAlpha"]), reverse=True)
    for mx in meta_extras[:15]:
        if mx["ticker"] not in seen_syms:
            top_pool.append(mx)
            seen_syms.add(mx["ticker"])

    fund_session = create_fresh_yf_session()
    raw_enriched = []
    consecutive_errors = 0

    for item in top_pool:
        try:
            fb_meta = stock_meta.get(item["ticker"], {})
            if consecutive_errors >= 6:
                fund = {
                    "companyName": fb_meta.get("companyName") or item["ticker"],
                    "sector": normalize_sector(fb_meta.get("sector")),
                    "industry": fb_meta.get("industry") or "",
                    "marketCapB": fb_meta.get("marketCapB"),
                    "epsGrowthYoY": None, "revGrowthYoY": None,
                    "epsPast5Y": None, "epsThisY": None, "epsNextY": None,
                    "salesPast5Y": None, "profitMarginPct": None, "instOwnPct": None,
                    "divYieldPct": None, "roePct": None, "debtToEquity": None,
                    "daysToEarnings": None, "nextEarningsDate": None, "earningsSafe": True
                }
            else:
                fund = fetch_fundamentals_and_earnings(item["ticker"], session=fund_session, meta_fallback=fb_meta)
                src_ok = fund.pop("_sourceOk", False)
                consecutive_errors = 0 if src_ok else (consecutive_errors + 1)

            merged = {**item, **fund}
            mc_b = merged["marketCapB"]
            # Universe floor: skip small caps below MIN_MARKET_CAP_B (default $2B). Unknown market cap is kept and flagged honestly.
            if mc_b is not None and mc_b < MIN_MARKET_CAP_B:
                continue
            merged["marketCapUnknown"] = bool(mc_b is None)

            eps_ok = (merged["epsGrowthYoY"] is None or merged["epsGrowthYoY"] > 0)
            rev_ok = (merged["revGrowthYoY"] is None or merged["revGrowthYoY"] > 0)
            mc_300m_ok = (mc_b is None or mc_b >= 0.3)
            mc_100m_ok = (mc_b is None or mc_b >= 0.1)

            pass_qts_factor = bool(merged["_passFacTech"] and mc_300m_ok and eps_ok and rev_ok)
            pass_daily_theme = bool(merged["_passDtTech"] and mc_100m_ok)
            pass_qts_rs = bool(merged["_passRsTech"] and mc_100m_ok)
            pass_pure_alpha = bool(merged["_passPaTech"] and mc_300m_ok)
            pass_vcp = bool(merged["_passVcpTech"])
            pass_meta_rs = bool(merged["_passMetaRs"] and mc_300m_ok)

            frameworks = []
            if pass_qts_factor:
                frameworks.append("QTS-FACTOR")
            if pass_daily_theme:
                frameworks.append("DAILY-THEME")
            if pass_qts_rs:
                frameworks.append("QTS-RS")
            if pass_pure_alpha:
                frameworks.append("PURE-ALPHA")
            if pass_vcp:
                frameworks.append("VCP")
            if pass_meta_rs:
                frameworks.append("META-RS")
            if merged.get("isBgu") or merged.get("isMonsterGap"):
                frameworks.append("BGU/GAP")
            if len(frameworks) == 0:
                frameworks.append("RS-LEADER")

            for tmp_k in ("_techHits", "_signalBonus", "_passFacTech", "_passDtTech", "_passRsTech", "_passPaTech", "_passVcpTech", "_passMetaRs", "dailyThemeTech", "qtsRsTech", "pureAlphaTech", "metaRsTech"):
                merged.pop(tmp_k, None)

            merged["passQtsFactor"] = pass_qts_factor
            merged["passDailyTheme"] = pass_daily_theme
            merged["passQtsRs"] = pass_qts_rs
            merged["passPureAlpha"] = pass_pure_alpha
            merged["passMinerviniVcp"] = pass_vcp
            merged["passMetaRs"] = pass_meta_rs
            merged["frameworks"] = frameworks
            merged["matchCount"] = int(len(frameworks))
            raw_enriched.append(merged)
            if consecutive_errors < 6:
                time.sleep(0.10)
        except Exception as err:
            print(f"[WARN] 審計 {item['ticker']} 失敗: {err}")
            consecutive_errors += 1
            continue

    # Group Move vs Lone Move counting across enriched candidates (by Industry or Sector)
    ind_counts = Counter((c.get("industry") or c.get("sector") or "Other") for c in raw_enriched)
    enriched = []
    for merged in raw_enriched:
        grp_key = merged.get("industry") or merged.get("sector") or "Other"
        peer_cnt = int(ind_counts.get(grp_key, 1))
        merged["groupPeerCount"] = peer_cnt
        merged["groupMove"] = bool(peer_cnt >= 2)
        audit_res = build_7_agent_committee_audit(merged, macro, sector_quad_map)
        merged.update(audit_res)
        enriched.append(merged)

    verdict_rank = {"APPROVE": 3, "CONDITIONAL": 2, "VETO": 1}
    enriched.sort(
        key=lambda x: (
            verdict_rank.get(x["committee"]["pmVerdict"], 0),
            x["matchCount"],
            x["committee"]["compositeScore"],
            x["rsRating"]
        ),
        reverse=True
    )

    # ==================== SHORT CANDIDATE RADAR ENRICHMENT ====================
    short_raw.sort(key=lambda x: (x["shortScore"], x["rewardRisk"], x["avgVol50M"]), reverse=True)
    short_candidates = []
    qt_l = macro["qtLight"]["light"]
    short_regime_tag = "STAGE4_TREND_SHORT" if qt_l == "RED" else ("TACTICAL_HEDGE_SHORT" if qt_l == "YELLOW" else "WATCHLIST_ONLY")
    short_regime_note = (
        "🔴 紅燈熊市：可部署空倉（總空倉上限 ≤50–75% 防跳空，必須即時掛 Stop Loss）" if qt_l == "RED"
        else ("🟡 黃燈震盪：僅限短線對沖減震，嚴禁 Net Short" if qt_l == "YELLOW"
              else "🟢 綠燈牛市：禁止做空，僅供觀察名單參考")
    )

    s_err = 0
    for sc in short_raw[:85]:
        if len(short_candidates) >= 60:
            break
        try:
            fb_meta = stock_meta.get(sc["ticker"], {})
            if s_err < 5:
                fund = fetch_fundamentals_and_earnings(sc["ticker"], session=fund_session, meta_fallback=fb_meta)
                ok = fund.pop("_sourceOk", False)
                s_err = 0 if ok else (s_err + 1)
            else:
                fund = {"companyName": fb_meta.get("companyName") or sc["ticker"], "sector": normalize_sector(fb_meta.get("sector")), "industry": fb_meta.get("industry") or "", "marketCapB": fb_meta.get("marketCapB"), "divYieldPct": None, "epsGrowthYoY": None, "revGrowthYoY": None, "earningsSafe": True, "daysToEarnings": None}

            mc_b = fund.get("marketCapB")
            if mc_b is not None and mc_b < 2.0:
                continue  # M09 戒律：只沽市值 > $2B
            div_y = fund.get("divYieldPct")
            if div_y is not None and div_y >= 2.5:
                continue  # M09 戒律：避開高息股

            sc_out = {
                **sc,
                "rsRating": rs_rating_map.get(sc["ticker"], 20),
                "companyName": fund.get("companyName") or sc["ticker"],
                "sector": normalize_sector(fund.get("sector")),
                "industry": fund.get("industry") or "",
                "marketCapB": mc_b,
                "epsGrowthYoY": fund.get("epsGrowthYoY"),
                "revGrowthYoY": fund.get("revGrowthYoY"),
                "divYieldPct": div_y,
                "earningsSafe": fund.get("earningsSafe", True),
                "daysToEarnings": fund.get("daysToEarnings"),
                "regimeTag": short_regime_tag,
                "regimeNote": short_regime_note,
                "vixCrowdedWarning": bool(macro.get("vix") is not None and macro["vix"] >= 28.0)
            }
            short_candidates.append(sc_out)
            if s_err < 5:
                time.sleep(0.08)
        except Exception:
            s_err += 1
            continue

    output = {
        "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "macro": macro,
        "etfRotation": etf_rotation,
        "universeCount": int(b_acc["validTotal"]),
        "matchedCount": int(len(enriched)),
        "shortMatchedCount": int(len(short_candidates)),
        "candidates": enriched,
        "shortCandidates": short_candidates
    }

    with open("vcp_signals.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)

    # ==================== EXPORT PERMANENT ZERO-COGS EOD PRICE FEED (prices_eod.json) ====================
    etf_price_syms = [
        "SPY", "QQQ", "TQQQ", "SQQQ", "QLD", "SOXX", "SOXL", "SOXS", "SMH", "IWM", "TNA", "DIA",
        "VOO", "VTI", "ARKK", "CIBR", "IGV", "AIQ", "XLK", "XLC", "XLY", "XLP", "XLE", "XLF",
        "XLV", "XLI", "XLB", "XLRE", "XLU", "XBI", "ITA", "URA", "TAN", "GLD", "SLV", "IBIT",
        "TLT", "SGOV", "BIL", "SHY", "HYG", "IEF", "RSP", "SPHB", "SPLV", "KWEB", "FFTY",
        "NVDL", "NVDU", "TSLL", "CONL", "MSTU", "PLTU", "BRK-B"
    ]
    latest_prices = dict(b_acc.get("latestPrices", {}))
    try:
        etf_df = yf.download(etf_price_syms, period="5d", interval="1d", group_by="ticker", progress=False, auto_adjust=True, threads=True)
        for esym in etf_price_syms:
            try:
                es = extract_series(extract_ticker_df(etf_df, esym, False), "Close")
                if len(es) > 0:
                    val = safe_float(es.iloc[-1])
                    if val and val > 0:
                        latest_prices[esym] = round(val, 2)
            except Exception:
                continue
    except Exception as e:
        print(f"[WARN] ETF EOD 報價匯出略過: {e}")

    prices_out = {
        "updatedAt": output["updatedAt"],
        "count": len(latest_prices),
        "prices": latest_prices
    }
    with open("prices_eod.json", "w", encoding="utf-8") as pf:
        json.dump(prices_out, pf, separators=(",", ":"))

    # ==================== EXPORT COMPACT SINGLE-STOCK VALIDATOR DB (stock_validator_db.json) ====================
    val_stocks = {}
    for vsym, vrec in b_acc.get("validatorRaw", {}).items():
        rs_r = rs_rating_map.get(vsym, 50)
        ad_g = grade_from_pct(ad_pct_map.get(vsym, 50))
        meta_s = stock_meta.get(vsym, {})
        pass_fac = 1 if (vrec["ft"] and rs_r >= 75) else 0
        pass_dt = 1 if (vrec["dt"] and rs_r >= 75) else 0
        pass_rs = 1 if (vrec["rt"] and rs_r >= 80) else 0
        pass_pa = 1 if (vrec["pt"] and rs_r >= 89 and ad_g == "A") else 0
        pass_vcp = 1 if (vrec["vt"] and rs_r >= 75) else 0
        pass_meta = 1 if (vrec["mt"] and (rs_r >= 85 or (vrec["r3h"] and vrec["slp20"] >= 3.0))) else 0
        val_stocks[vsym] = {
            **{k: v for k, v in vrec.items() if k not in ("ft", "dt", "rt", "pt", "vt", "mt")},
            "rs": rs_r,
            "ad": ad_g,
            "f": [pass_fac, pass_dt, pass_rs, pass_pa, pass_vcp, pass_meta],
            "mc": pass_fac + pass_dt + pass_rs + pass_pa + pass_vcp + pass_meta,
            "sec": normalize_sector(meta_s.get("sector")),
            "nm": (meta_s.get("companyName") or vsym)[:36],
        }
    val_out = {
        "updatedAt": output["updatedAt"],
        "count": len(val_stocks),
        "stocks": val_stocks,
    }
    with open("stock_validator_db.json", "w", encoding="utf-8") as vf:
        json.dump(val_out, vf, separators=(",", ":"), ensure_ascii=False)

    # ==================== EXPORT COMPACT INTERACTIVE CHART OHLCV (charts_ohlcv.json) ====================
    try:
        chart_syms = sorted(list(set(
            ["SPY", "QQQ", "PANW", "ANET", "CRWD", "GOOG", "TQQQ", "IBM", "AVGO", "AMZN", "NVDA", "META", "AAPL", "MSFT"]
            + [c["ticker"] for c in enriched]
            + [s["ticker"] for s in short_candidates]
        )))
        ch_df = yf.download(chart_syms, period="1y", interval="1d", group_by="ticker", progress=False, auto_adjust=True, threads=True)
        ohlcv_out = {}
        spy_close_pairs = []
        for csym in chart_syms:
            try:
                sub = extract_ticker_df(ch_df, csym, len(chart_syms) == 1)
                if sub is None or sub.empty:
                    continue
                sub = sub[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).tail(260)
                if len(sub) < 20:
                    continue
                bars = []
                for idx_dt, row in sub.iterrows():
                    d_str = pd.to_datetime(idx_dt).strftime("%Y-%m-%d")
                    o_v = safe_float(row["Open"], row["Close"])
                    h_v = safe_float(row["High"], row["Close"])
                    l_v = safe_float(row["Low"], row["Close"])
                    c_v = safe_float(row["Close"])
                    v_v = int(safe_float(row["Volume"], 0))
                    if c_v is not None and c_v > 0:
                        bars.append([d_str, round(o_v, 2), round(h_v, 2), round(l_v, 2), round(c_v, 2), v_v])
                if bars:
                    ohlcv_out[csym] = bars
                    if csym == "SPY":
                        spy_close_pairs = [[b[0], b[4]] for b in bars]
            except Exception:
                continue
        charts_payload = {
            "updatedAt": output["updatedAt"],
            "count": len(ohlcv_out),
            "spy": spy_close_pairs,
            "ohlcv": ohlcv_out,
        }
        with open("charts_ohlcv.json", "w", encoding="utf-8") as cf:
            json.dump(charts_payload, cf, separators=(",", ":"))
        print(f"[CHARTS] 已匯出 {len(ohlcv_out)} 隻互動 K 線數據至 charts_ohlcv.json")
    except Exception as ce:
        print(f"[WARN] charts_ohlcv.json 匯出略過: {ce}")

    # ==================== EXPORT 3-MINUTE STOCK BRIEFS & REAL CATALYSTS (stock_briefs.json) ====================
    try:
        brief_syms = sorted(list(set(
            ["PANW", "ANET", "CRWD", "GOOG", "TQQQ", "IBM", "AVGO", "AMZN", "NVDA", "META", "AAPL", "MSFT", "TSLA", "PLTR", "QLYS", "FTNT", "AMD", "TXN", "MPWR"]
            + [c["ticker"] for c in enriched]
            + [s["ticker"] for s in short_candidates]
        )))

        def _fetch_one_brief(bsym):
            try:
                tk = yf.Ticker(bsym)
                info = tk.info or {}
                summary_raw = str(info.get("longBusinessSummary") or "").strip()
                # Keep crisp 2-3 sentence business overview (~420 chars max)
                if len(summary_raw) > 420:
                    cut = summary_raw[:420]
                    dot = cut.rfind(".")
                    summary_raw = (cut[:dot + 1] if dot > 180 else cut + "...").strip()
                gm = info.get("grossMargins")
                om = info.get("operatingMargins")
                roe = info.get("returnOnEquity")
                rev_g = info.get("revenueGrowth")
                eps_g = info.get("earningsQuarterlyGrowth")
                tgt = info.get("targetMeanPrice")
                cur_p = info.get("currentPrice") or info.get("regularMarketPrice")
                upside = round(((float(tgt) / float(cur_p)) - 1.0) * 100.0, 1) if (tgt and cur_p and float(cur_p) > 0) else None
                rec = str(info.get("recommendationKey") or "").replace("_", " ").upper() or None
                mcap = info.get("marketCap")

                news_items = []
                raw_news = tk.news or []
                for it in raw_news[:6]:
                    c_obj = it.get("content") if isinstance(it, dict) and isinstance(it.get("content"), dict) else None
                    if c_obj:
                        title = str(c_obj.get("title") or "").strip()
                        pub = str((c_obj.get("provider") or {}).get("displayName") or "").strip()
                        pdate = str(c_obj.get("pubDate") or "")[:10]
                        url_obj = c_obj.get("canonicalUrl") or c_obj.get("clickThroughUrl") or {}
                        link = str(url_obj.get("url") or "").strip()
                    else:
                        title = str(it.get("title") or "").strip()
                        pub = str(it.get("publisher") or "").strip()
                        ts = it.get("providerPublishTime")
                        pdate = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d") if ts else ""
                        link = str(it.get("link") or "").strip()
                    if title:
                        news_items.append({"t": title, "p": pub, "d": pdate, "u": link})
                    if len(news_items) >= 5:
                        break

                return bsym, {
                    "name": info.get("shortName") or info.get("longName") or bsym,
                    "industry": info.get("industry") or "",
                    "sector": info.get("sector") or "",
                    "mcapB": round(float(mcap) / 1e9, 2) if mcap else None,
                    "summary": summary_raw,
                    "gmPct": round(float(gm) * 100.0, 1) if gm is not None else None,
                    "omPct": round(float(om) * 100.0, 1) if om is not None else None,
                    "roePct": round(float(roe) * 100.0, 1) if roe is not None else None,
                    "revGrowthPct": round(float(rev_g) * 100.0, 1) if rev_g is not None else None,
                    "epsGrowthPct": round(float(eps_g) * 100.0, 1) if eps_g is not None else None,
                    "targetMean": round(float(tgt), 2) if tgt else None,
                    "upsidePct": upside,
                    "analystRec": rec,
                    "news": news_items,
                }
            except Exception:
                return bsym, None

        briefs_map = {}
        with ThreadPoolExecutor(max_workers=8) as ex:
            for bsym, bdata in ex.map(_fetch_one_brief, brief_syms):
                if bdata and (bdata.get("summary") or bdata.get("news")):
                    briefs_map[bsym] = bdata

        briefs_payload = {
            "updatedAt": output["updatedAt"],
            "count": len(briefs_map),
            "briefs": briefs_map,
        }
        with open("stock_briefs.json", "w", encoding="utf-8") as bf:
            json.dump(briefs_payload, bf, separators=(",", ":"), ensure_ascii=False)
        print(f"[BRIEFS] 已匯出 {len(briefs_map)} 隻 3 分鐘核心優勢與真實新聞催化劑至 stock_briefs.json")
    except Exception as be:
        print(f"[WARN] stock_briefs.json 匯出略過: {be}")

    # ==================== EXPORT 1-YEAR MACRO INTERACTIVE HISTORY (macro_history_1y.json) ====================
    try:
        m_syms = ["SPY", "QQQ", "IWM", "RSP", "SPHB", "SPLV", "^VIX", "^VIX3M", "^TNX", "HYG", "IEF"]
        m_df = yf.download(m_syms, period="15mo", interval="1d", group_by="ticker", progress=False, auto_adjust=True, threads=True)
        m_close = {}
        for ms in m_syms:
            sub = extract_ticker_df(m_df, ms, False)
            if sub is not None and not sub.empty and "Close" in sub.columns:
                s_c = sub["Close"].dropna()
                s_c.index = pd.to_datetime(s_c.index).strftime("%Y-%m-%d")
                m_close[ms] = s_c

        def _fetch_fred_1y(series_id):
            out_s = {}
            for _attempt in range(2):
                try:
                    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
                    r = requests.get(url, timeout=25, headers={"User-Agent": "Mozilla/5.0"})
                    if r.status_code == 200:
                        lines = r.text.strip().splitlines()[1:]
                        for ln in lines[-350:]:
                            parts = ln.split(",")
                            if len(parts) == 2 and parts[1] not in ("", "."):
                                out_s[parts[0].strip()] = round(float(parts[1]), 2)
                        if out_s:
                            return out_s
                except Exception:
                    continue
            return out_s

        hy_map = _fetch_fred_1y("BAMLH0A0HYM2")
        ccc_map = _fetch_fred_1y("BAMLH0A3HYC")

        # Resilient fallback: merge already-fetched macro indicators & previous macro_history_1y.json so FRED timeouts NEVER wipe HY/CCC OAS!
        try:
            if os.path.exists("macro_history_1y.json"):
                with open("macro_history_1y.json", "r", encoding="utf-8") as prev_mf:
                    prev_rows = json.load(prev_mf).get("rows", [])
                for pr in prev_rows:
                    pd_dt = pr.get("d")
                    if pd_dt:
                        if pr.get("hyOas") is not None and pd_dt not in hy_map:
                            hy_map[pd_dt] = round(float(pr["hyOas"]), 2)
                        if pr.get("cccOas") is not None and pd_dt not in ccc_map:
                            ccc_map[pd_dt] = round(float(pr["cccOas"]), 2)
        except Exception:
            pass
        try:
            m_inds = (output.get("macro") or {}).get("indicators") or {}
            hy_ind = m_inds.get("hyOas") or {}
            for d_i, v_i in zip(hy_ind.get("dates") or [], hy_ind.get("values") or []):
                if v_i is not None and str(d_i) not in hy_map:
                    hy_map[str(d_i)] = round(float(v_i), 2)
            ccc_ind = m_inds.get("creditGrades") or {}
            for d_i, v_i in zip(ccc_ind.get("dates") or [], ccc_ind.get("values") or []):
                if v_i is not None and str(d_i) not in ccc_map:
                    ccc_map[str(d_i)] = round(float(v_i), 2)
        except Exception:
            pass

        spy_s = m_close.get("SPY")
        if spy_s is not None and len(spy_s) >= 60:
            spy_sma50 = spy_s.rolling(50).mean()
            spy_sma200 = spy_s.rolling(200).mean()
            dates_1y = list(spy_s.index[-255:])

            # Real 1-Year Daily 52W Net Highs - Lows ($USHL-style) across SPX + NDX liquid constituents (2y window for true 252d rolling)
            breadth_net_map = {}
            breadth_ma10_map = {}
            breadth_universe_cnt = 0
            try:
                b_syms = sorted(list(set(sp500_set) | set(ndx100_set)))
                if b_syms:
                    d_idx = pd.Index(dates_1y)
                    nh_arr = np.zeros(len(dates_1y), dtype=np.int32)
                    nl_arr = np.zeros(len(dates_1y), dtype=np.int32)
                    for bi in range(0, len(b_syms), 180):
                        chunk = b_syms[bi:bi + 180]
                        b_df = yf.download(chunk, period="2y", interval="1d", group_by="ticker", progress=False, auto_adjust=True, threads=True)
                        if b_df is None or b_df.empty:
                            continue
                        is_s = len(chunk) == 1
                        for bsym in chunk:
                            try:
                                sub_b = extract_ticker_df(b_df, bsym, is_s)
                                if sub_b is None or sub_b.empty or "High" not in sub_b.columns or "Low" not in sub_b.columns:
                                    continue
                                hb = sub_b["High"].dropna()
                                lb = sub_b["Low"].dropna()
                                if len(hb) < 200 or len(lb) < 200:
                                    continue
                                hb.index = pd.to_datetime(hb.index).strftime("%Y-%m-%d")
                                lb.index = pd.to_datetime(lb.index).strftime("%Y-%m-%d")
                                hb = hb[~hb.index.duplicated(keep="last")]
                                lb = lb[~lb.index.duplicated(keep="last")]
                                rh = hb.rolling(252, min_periods=180).max()
                                rl = lb.rolling(252, min_periods=180).min()
                                nh_arr += (hb >= rh * 0.995).reindex(d_idx, fill_value=False).to_numpy(dtype=np.int32)
                                nl_arr += (lb <= rl * 1.005).reindex(d_idx, fill_value=False).to_numpy(dtype=np.int32)
                                breadth_universe_cnt += 1
                            except Exception:
                                continue
                    if breadth_universe_cnt >= 50:
                        net_s = pd.Series(nh_arr - nl_arr, index=dates_1y, dtype=float)
                        ma10_s = net_s.rolling(10, min_periods=1).mean()
                        for dt_b in dates_1y:
                            breadth_net_map[dt_b] = int(round(net_s.loc[dt_b]))
                            breadth_ma10_map[dt_b] = round(float(ma10_s.loc[dt_b]), 1)
            except Exception as be:
                print(f"[WARN] 1Y $USHL 市寬計算略過: {be}")

            rows_1y = []
            prior_hy = [v for k, v in sorted(hy_map.items()) if k <= dates_1y[0]]
            prior_ccc = [v for k, v in sorted(ccc_map.items()) if k <= dates_1y[0]]
            last_hy = prior_hy[-1] if prior_hy else None
            last_ccc = prior_ccc[-1] if prior_ccc else None
            for dt in dates_1y:
                if dt in hy_map:
                    last_hy = hy_map[dt]
                if dt in ccc_map:
                    last_ccc = ccc_map[dt]
                sp = round(float(spy_s.loc[dt]), 2)
                qq = round(float(m_close["QQQ"].loc[dt]), 2) if ("QQQ" in m_close and dt in m_close["QQQ"].index) else None
                iw = round(float(m_close["IWM"].loc[dt]), 2) if ("IWM" in m_close and dt in m_close["IWM"].index) else None
                s50 = round(float(spy_sma50.loc[dt]), 2) if pd.notna(spy_sma50.loc[dt]) else None
                s200 = round(float(spy_sma200.loc[dt]), 2) if pd.notna(spy_sma200.loc[dt]) else None
                rsp_r = round(float(m_close["RSP"].loc[dt]) / sp, 4) if ("RSP" in m_close and dt in m_close["RSP"].index and sp > 0) else None
                sphb_v = float(m_close["SPHB"].loc[dt]) if ("SPHB" in m_close and dt in m_close["SPHB"].index) else None
                splv_v = float(m_close["SPLV"].loc[dt]) if ("SPLV" in m_close and dt in m_close["SPLV"].index) else None
                rs_on = round(sphb_v / splv_v, 4) if (sphb_v and splv_v and splv_v > 0) else None
                vx = round(float(m_close["^VIX"].loc[dt]), 2) if ("^VIX" in m_close and dt in m_close["^VIX"].index) else None
                vx3 = float(m_close["^VIX3M"].loc[dt]) if ("^VIX3M" in m_close and dt in m_close["^VIX3M"].index) else None
                vx_r = round(vx / vx3, 3) if (vx is not None and vx3 and vx3 > 0) else None
                us10y = round(float(m_close["^TNX"].loc[dt]), 2) if ("^TNX" in m_close and dt in m_close["^TNX"].index) else None
                hyg_v = float(m_close["HYG"].loc[dt]) if ("HYG" in m_close and dt in m_close["HYG"].index) else None
                ief_v = float(m_close["IEF"].loc[dt]) if ("IEF" in m_close and dt in m_close["IEF"].index) else None
                hyg_ief = round(hyg_v / ief_v, 4) if (hyg_v and ief_v and ief_v > 0) else None
                rows_1y.append({
                    "d": dt, "spy": sp, "qqq": qq, "iwm": iw, "s50": s50, "s200": s200,
                    "rspSpy": rsp_r, "sphbSplv": rs_on,
                    "vix": vx, "vixTerm": vx_r,
                    "us10y": us10y, "hygIef": hyg_ief, "hyOas": last_hy, "cccOas": last_ccc,
                    "netNhNl": breadth_net_map.get(dt), "netNhNlMa10": breadth_ma10_map.get(dt)
                })
            mh_payload = {
                "updatedAt": output["updatedAt"],
                "count": len(rows_1y),
                "breadthUniverseCount": breadth_universe_cnt,
                "rows": rows_1y,
            }
            with open("macro_history_1y.json", "w", encoding="utf-8") as mf:
                json.dump(mh_payload, mf, separators=(",", ":"))
            print(f"[MACRO-1Y] 已匯出 {len(rows_1y)} 個交易日 1 年宏觀歷史至 macro_history_1y.json")
    except Exception as me:
        print(f"[WARN] macro_history_1y.json 匯出略過: {me}")

    print(f"完成！已輸出 {len(enriched)} 隻做多候選股 + {len(short_candidates)} 隻熊市沽空候選股，並更新 {len(latest_prices)} 隻收市價及 {len(val_stocks)} 隻單股體檢數據庫")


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
            "shortMatchedCount": 0,
            "candidates": [],
            "shortCandidates": []
        }
        with open("vcp_signals.json", "w", encoding="utf-8") as f:
            json.dump(fallback, f, ensure_ascii=False, indent=2)
    sys.exit(0)
