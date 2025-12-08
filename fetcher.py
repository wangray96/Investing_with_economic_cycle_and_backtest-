import yfinance as yf
import pandas as pd
import os
from fredapi import Fred

# =======================================================
# 0. 讀取 API 金鑰（FRED + ALFRED 共用）
# =======================================================
FRED_API_KEY = os.getenv("FRED_API_KEY")
if not FRED_API_KEY:
    raise ValueError("❌ 未找到 FRED_API_KEY！請先設定：export FRED_API_KEY=xxxxx")

fred = Fred(api_key=FRED_API_KEY)


def fetch_index_data(tickers, start="1960-01-01", end=None, interval="1d"):
    """
    從 Yahoo Finance 抓取多個股價指數資料，並回傳 Long Format DataFrame。
    會自動處理 MultiIndex 欄位結構並統一欄位命名。
    """
    data = yf.download(tickers, start=start, end=end, interval=interval, auto_adjust=False)
    print("📊 Columns 結構：", data.columns[:10])

    # === 處理 MultiIndex 結構 ===
    if isinstance(data.columns, pd.MultiIndex):
        df = data.stack(level=1).reset_index()  # 展開第二層 ticker
    else:
        df = data.reset_index()
        df["ticker"] = tickers[0]

    # === 統一欄位名稱（處理不同版本命名差異）===
    rename_map = {
        "Date": "date",
        "Ticker": "ticker",     # 有些版本用 Ticker
        "level_1": "ticker",    # 有些版本用 level_1
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    }
    df = df.rename(columns=rename_map)

    # === 檢查欄位名稱 ===
    print("📋 目前欄位：", df.columns.tolist())

    if "ticker" not in df.columns:
        raise KeyError(f"⚠️ 無法找到 'ticker' 欄位，目前欄位: {df.columns.tolist()}")
    if "date" not in df.columns:
        raise KeyError(f"⚠️ 無法找到 'date' 欄位，目前欄位: {df.columns.tolist()}")

    # === 排序與清理 ===
    df = df.sort_values(["ticker", "date"]).dropna(subset=["close"]).reset_index(drop=True)

    print(f"✅ 共下載 {df['ticker'].nunique()} 個指數，總筆數 {len(df):,}。")
    return df


def fetch_fred_series(
        series_id,
        start_date="1947-01-01",
        end_date=None,
        add_yoy=False,
        add_qoq=False,
        add_mom=False,
        add_saar=False,
        add_delta=False,
):
    """
        從 FRED 抓取任意指標，支援自動計算：
          - YoY: 年增率（百分比）
          - QoQ: 季增率（百分比）
          - MoM: 月增率（百分比）
          - SAAR: 年化增率（百分比）
          - Δ: 變化量（例如新增就業人數）
        """
    # === 1️⃣ 驗證 API 金鑰 ===
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        raise ValueError("❌ 未找到 FRED_API_KEY，請先設定環境變數！")

    fred = Fred(api_key=api_key)

    # === 2️⃣ 抓取資料 ===
    try:
        series = fred.get_series(series_id, observation_start=start_date, observation_end=end_date)
    except Exception as e:
        raise RuntimeError(f"❌ 抓取 FRED 資料失敗，series_id={series_id}，錯誤：{e}")

    # === 3️⃣ 整理 DataFrame ===
    df = series.to_frame(name=series_id)
    df.index.name = "date"
    df.reset_index(inplace=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # === 4️⃣ 自動判斷資料頻率 ===
    if len(df) < 5:
        freq = "unknown"
    else:
        delta = (df["date"].diff().median()).days
        if delta < 45:
            freq = "monthly"
        elif delta < 120:
            freq = "quarterly"
        else:
            freq = "annual"

    print(f"📆 偵測頻率：{freq}")

    # === 5️⃣ 年增率 YoY ===
    if add_yoy and freq in ["monthly", "quarterly"]:
        periods = 12 if freq == "monthly" else 4
        yoy_col = f"{series_id}_yoy"
        df[yoy_col] = df[series_id].pct_change(periods=periods) * 100
        print(f"🧮 已新增 {yoy_col} （與 {periods} 期前相比）")
    elif add_yoy:
        print("⚠️ 非月或季資料，略過 YoY 計算。")

        # === 6️⃣ 季增率 QoQ ===
    if add_qoq and freq == "quarterly":
        qoq_col = f"{series_id}_qoq"
        df[qoq_col] = df[series_id].pct_change(periods=1) * 100
        print(f"🧮 已新增 {qoq_col} （季增率 %）")
    elif add_qoq:
        print("⚠️ 非季資料，略過 QoQ 計算。")

        # === 7️⃣ 月增率 MoM ===
    if add_mom and freq == "monthly":
        mom_col = f"{series_id}_mom"
        df[mom_col] = df[series_id].pct_change(periods=1) * 100
        print(f"🧮 已新增 {mom_col} （月增率 %）")
    elif add_mom:
        print("⚠️ 非月資料，略過 MoM 計算。")

        # === 8️⃣ SAAR 年化增率 ===
    if add_saar and freq in ["quarterly", "monthly"]:
        power = 4 if freq == "quarterly" else 12
        saar_col = f"{series_id}_saar"
        df[saar_col] = ((df[series_id] / df[series_id].shift(1)) ** power - 1) * 100
        print(f"🧮 已新增 {saar_col} （以 {freq} 為基準年化 %）")
    elif add_saar:
        print("⚠️ 非月或季資料，略過 SAAR 計算。")

    # === 9️⃣ 變化量 Δ（新增數值）===
    if add_delta:
        delta_col = f"{series_id}_delta"
        df[delta_col] = df[series_id].diff()
        print(f"🧮 已新增 {delta_col}（變化量）")

    df = df.dropna(subset=[series_id]).reset_index(drop=True)
    print(f"✅ 已抓取 FRED 指標 {series_id}，共 {len(df):,} 筆資料。")
    return df


