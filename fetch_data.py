import json
import os
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import requests
import yfinance as yf

TW_TZ = timezone(timedelta(hours=8))

def calc_wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(50.0)

def fetch_cnn_fng():
    url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://edition.cnn.com/",
        "Origin": "https://edition.cnn.com",
    }
    raw = None
    try:
        r = requests.get(url, headers=headers, timeout=20)
        if r.status_code == 200:
            raw = r.json()
    except Exception:
        pass

    if raw is None:
        try:
            from curl_cffi import requests as cffi_requests
            r = cffi_requests.get(url, impersonate="chrome", timeout=20)
            if r.status_code == 200:
                raw = r.json()
        except Exception:
            pass

    fng_map = {}
    latest_score = None
    prev_close = None

    if raw:
        cur = raw.get("fear_and_greed", {})
        if cur.get("score") is not None:
            latest_score = round(float(cur["score"]), 1)
        if cur.get("previous_close") is not None:
            prev_close = round(float(cur["previous_close"]), 1)
        hist = raw.get("fear_and_greed_historical", {}).get("data", [])
        for pt in hist:
            if pt.get("x") is not None and pt.get("y") is not None:
                dt_str = datetime.fromtimestamp(pt["x"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
                fng_map[dt_str] = round(float(pt["y"]), 1)
        if cur.get("timestamp") and latest_score is not None:
            ts_date = str(cur["timestamp"])[:10]
            fng_map[ts_date] = latest_score
    elif os.path.exists("data.json"):
        # 若 CNN 暫時限流，沿用舊檔中的 CNN 歷史資料避免中斷
        with open("data.json", "r", encoding="utf-8") as f:
            old = json.load(f)
            for row in old.get("daily", []):
                if row.get("cnn") is not None:
                    fng_map[row["date"]] = row["cnn"]
            latest_score = old.get("meta", {}).get("cnn_latest")
            prev_close = old.get("meta", {}).get("cnn_prev_close")

    return fng_map, latest_score, prev_close

def fetch_ticker_df(symbol: str) -> pd.DataFrame:
    df = yf.Ticker(symbol).history(period="8y", interval="1d", auto_adjust=False)
    df = df[["Close"]].dropna().copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df

def calc_5y_percentile(series: pd.Series) -> pd.Series:
    vals = series.values
    out = np.full(len(vals), np.nan)
    for i in range(len(vals)):
        start = max(0, i - 1260 + 1)
        window = vals[start:i + 1]
        out[i] = round(float(np.mean(window <= vals[i]) * 100), 1)
    return pd.Series(out, index=series.index)

def main():
    voo = fetch_ticker_df("VOO")
    qqq = fetch_ticker_df("QQQ")
    vix = fetch_ticker_df("^VIX")
    vxn = fetch_ticker_df("^VXN")
    fng_map, cnn_latest, cnn_prev = fetch_cnn_fng()

    def enrich_equity(df: pd.DataFrame) -> pd.DataFrame:
        c = df["Close"]
        out = pd.DataFrame(index=df.index)
        out["close"] = c
        out["chg"] = c.pct_change() * 100
        out["dd252"] = (c / c.rolling(252, min_periods=1).max() - 1) * 100
        out["ema200d"] = c.ewm(span=200, adjust=False).mean()
        weekly = c.resample("W-FRI").last().dropna()
        w_ema200 = weekly.ewm(span=200, adjust=False).mean()
        out["ema200w"] = w_ema200.reindex(df.index, method="ffill")
        out["rsi"] = calc_wilder_rsi(c, 14)
        return out

    def enrich_vol(df: pd.DataFrame) -> pd.DataFrame:
        c = df["Close"]
        out = pd.DataFrame(index=df.index)
        out["close"] = c
        out["chg"] = c.pct_change() * 100
        out["pct5y"] = calc_5y_percentile(c)
        return out

    voo_e = enrich_equity(voo)
    qqq_e = enrich_equity(qqq)
    vix_e = enrich_vol(vix)
    vxn_e = enrich_vol(vxn)

    # 對齊共同交易日（近 160 個交易日供圖表流暢顯示）
    common_idx = voo_e.index.intersection(qqq_e.index).intersection(vix_e.index).intersection(vxn_e.index)
    recent_idx = common_idx[-160:]

    daily = []
    last_known_cnn = cnn_latest if cnn_latest is not None else 50.0
    for dt in recent_idx:
        d_str = dt.strftime("%Y-%m-%d")
        if d_str in fng_map:
            last_known_cnn = fng_map[d_str]
        def r2(v):
            return None if pd.isna(v) else round(float(v), 2)
        def r1(v):
            return None if pd.isna(v) else round(float(v), 1)
        daily.append({
            "date": d_str,
            "cnn": r1(fng_map.get(d_str, last_known_cnn)),
            "voo": {
                "price": r2(voo_e.loc[dt, "close"]),
                "chg": r2(voo_e.loc[dt, "chg"]),
                "dd252": r2(voo_e.loc[dt, "dd252"]),
                "ema200d": r2(voo_e.loc[dt, "ema200d"]),
                "ema200w": r2(voo_e.loc[dt, "ema200w"]),
                "rsi": r2(voo_e.loc[dt, "rsi"]),
                "vol": r2(vix_e.loc[dt, "close"]),
                "vol_chg": r2(vix_e.loc[dt, "chg"]),
                "vol_pct5y": r1(vix_e.loc[dt, "pct5y"]),
            },
            "qqq": {
                "price": r2(qqq_e.loc[dt, "close"]),
                "chg": r2(qqq_e.loc[dt, "chg"]),
                "dd252": r2(qqq_e.loc[dt, "dd252"]),
                "ema200d": r2(qqq_e.loc[dt, "ema200d"]),
                "ema200w": r2(qqq_e.loc[dt, "ema200w"]),
                "rsi": r2(qqq_e.loc[dt, "rsi"]),
                "vol": r2(vxn_e.loc[dt, "close"]),
                "vol_chg": r2(vxn_e.loc[dt, "chg"]),
                "vol_pct5y": r1(vxn_e.loc[dt, "pct5y"]),
            },
        })

    # 若最新一天 CNN 有更即時的分數則更新
    if daily and cnn_latest is not None:
        daily[-1]["cnn"] = cnn_latest

    # VIX 近 1 年週線與 52W / 50D 統計（對應第二張圖）
    vix_252 = vix["Close"].tail(252)
    vix_50d = vix["Close"].tail(50).mean()
    vix_weekly = vix["Close"].resample("W-FRI").last().dropna().tail(53)
    weekly_series = [
        {"date": idx.strftime("%Y-%m-%d"), "val": round(float(val), 2)}
        for idx, val in vix_weekly.items()
    ]

    now_tw = datetime.now(TW_TZ)
    payload = {
        "meta": {
            "updated_tw": now_tw.strftime("%Y-%m-%d %H:%M"),
            "latest_date": daily[-1]["date"] if daily else "",
            "cnn_latest": daily[-1]["cnn"] if daily else cnn_latest,
            "cnn_prev_close": cnn_prev if cnn_prev is not None else (daily[-2]["cnn"] if len(daily) > 1 else None),
            "vix_52w_low": round(float(vix_252.min()), 2),
            "vix_50d_sma": round(float(vix_50d), 2),
            "vix_52w_high": round(float(vix_252.max()), 2),
        },
        "daily": daily,
        "vix_weekly": weekly_series,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    print(f"Updated data.json successfully at {payload['meta']['updated_tw']} (latest: {payload['meta']['latest_date']})")

if __name__ == "__main__":
    main()
