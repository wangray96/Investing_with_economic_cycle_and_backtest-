
# ============================================================
#  🔥 plotter.py v4.0
#  - 嚴格 Boolean
#  - 週頻 → 月頻（取每月最後一週）
#  - 月初唯一 index
#  - Composite voting
#  - Composite Panels：同步 crosshair + 左上方日期 info box
#  - 股價疊圖：Composite 直線 + Recession 灰底
# ============================================================


from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
import matplotlib.cm as cm         # ← 新增
from matplotlib.lines import Line2D # ← 新增



# ============================================================
# 路徑工具
# ============================================================

def _get_project_paths():
    """
    取得專案的標準資料夾路徑：
    root/
      econdata_test/
      data/
        raw/
        processed/
    """
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    return root, data_dir, raw_dir, processed_dir


# ============================================================
# 小工具：安全轉成 tz-naive Timestamp
# ============================================================

def _to_ts(x):
    if x is None:
        return None
    if isinstance(x, pd.Timestamp):
        return x.tz_localize(None) if x.tz is not None else x
    dt = pd.to_datetime(x)
    if isinstance(dt, pd.Timestamp) and dt.tz is not None:
        dt = dt.tz_localize(None)
    return pd.Timestamp(dt)


# ============================================================
# 共用：衰退 shading（依起訖日期）
# ============================================================

def add_recession_shading(
    ax,
    start_date=None,
    end_date=None,
):
    """
    將 NBER 衰退區間畫在任何有 date x 軸的圖上。
    start_date / end_date 用來限制顯示範圍。
    """
    _, _, raw_dir, _ = _get_project_paths()
    rec_path = raw_dir / "USRECQ_recission_usa.parquet"

    if not rec_path.exists():
        print(f"⚠️ 找不到衰退檔案：{rec_path}")
        return

    df = pd.read_parquet(rec_path)
    if "date" not in df.columns or "USRECQ" not in df.columns:
        print("⚠️ 衰退檔案缺少 'date' 或 'USRECQ' 欄位")
        return

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")

    rec_m = df["USRECQ"].astype(float).resample("M").ffill()

    if start_date is not None:
        rec_m = rec_m[rec_m.index >= _to_ts(start_date)]
    if end_date is not None:
        rec_m = rec_m[rec_m.index <= _to_ts(end_date)]

    if rec_m.empty:
        return

    in_rec = False
    start = None

    for dt, val in rec_m.items():
        if val >= 0.5 and not in_rec:
            start = dt
            in_rec = True
        elif val < 0.5 and in_rec:
            ax.axvspan(start, dt, color="lightgray", alpha=0.35)
            in_rec = False

    if in_rec:
        ax.axvspan(start, rec_m.index[-1], color="lightgray", alpha=0.35)



# ============================================================
# 0. 嚴格 Boolean 清洗
# ============================================================

def strict_bool_convert_series(s: pd.Series) -> pd.Series:
    """
    將任意類型轉換成 True / False / NaN。
    可接受：
      True/False、1/0、"true"/"false"、數字、空字串、NaN
    """
    def parse(x):
        if isinstance(x, bool):
            return x
        if pd.isna(x):
            return np.nan
        if isinstance(x, (int, float)):
            return bool(x)
        if isinstance(x, str):
            t = x.strip().lower()
            if t in ("true", "1", "t", "yes"):
                return True
            if t in ("false", "0", "f", "no", ""):
                return False
        return np.nan

    return s.map(parse)


# ============================================================
# 1. weekly → monthly（每月最後一週）
# ============================================================

def unify_weekly_to_monthly_last(sig: pd.Series) -> pd.Series:
    sig = sig.copy()
    sig.index = pd.to_datetime(sig.index)
    return sig.resample("M").max()


# ============================================================
# 2. 月頻標準化（月初 timestamp）
# ============================================================

def enforce_monthly_index(sig: pd.Series) -> pd.Series:
    sig = sig.copy()
    sig.index = pd.to_datetime(sig.index)
    sig.index = sig.index.to_period("M").to_timestamp("M")  # 月末 or 月初? 改月初更合理
    sig.index = sig.index.to_period("M").to_timestamp()
    sig = sig[~sig.index.duplicated(keep="last")]
    return sig


# ============================================================
# 3. 自動偵測頻率 → 月頻
# ============================================================

def unify_signal_frequency(sig: pd.Series, freq_hint: str = None) -> pd.Series:
    """
    自動處理週/月/季資料並統一為月頻。
    """
    sig = strict_bool_convert_series(sig)
    idx = pd.to_datetime(sig.index)

    if freq_hint:
        if freq_hint.upper().startswith("W"):
            sig = unify_weekly_to_monthly_last(sig)
        elif freq_hint.upper().startswith("Q"):
            sig.index = idx
            sig = sig.resample("M").ffill()
        return enforce_monthly_index(sig)

    inferred = pd.infer_freq(idx)
    sig.index = idx

    if inferred is None:
        return enforce_monthly_index(sig)

    if inferred.startswith("W"):
        sig = unify_weekly_to_monthly_last(sig)
    elif inferred.startswith("Q"):
        sig = sig.resample("M").ffill()

    return enforce_monthly_index(sig)


# ============================================================
# 4. Composite Voting
# ============================================================

def build_composite_signal(all_signals: dict[str, pd.Series], threshold: float = 0.5):
    """
    輸出：
      composite  : Boolean 月頻 signal
      ratio      : True 比例
      df_matrix  : 每個 signal 的 1/0/NaN 投票表
    """
    # 統一所有 index 的 union
    all_idx = None
    for sig in all_signals.values():
        all_idx = sig.index if all_idx is None else all_idx.union(sig.index)
    all_idx = all_idx.sort_values()

    df = pd.DataFrame(index=all_idx, dtype="float64")

    for name, sig in all_signals.items():
        s = strict_bool_convert_series(sig.reindex(all_idx))
        df[name] = s.map(lambda v: 1.0 if v is True else (0.0 if v is False else np.nan))

    ratio = df.mean(axis=1).fillna(0.0)
    composite = (ratio >= threshold).astype(bool)
    composite.name = f"Composite(th={threshold})"

    return composite, ratio, df


# ============================================================
# 5. raw 主圖（附 crosshair）
# ============================================================

def plot_raw_with_signal(s: pd.Series, raw_turn: pd.Series, signal: pd.Series, title: str = ""):

    s = s.copy()
    s.index = pd.to_datetime(s.index)

    raw_turn = strict_bool_convert_series(raw_turn)
    signal = strict_bool_convert_series(signal)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(s.index, s.values, label="value")

    ax.scatter(s.index[raw_turn == True], s[raw_turn == True],
               s=60, edgecolors="black", facecolors="none", label="raw turning")
    ax.scatter(s.index[signal == True], s[signal == True],
               s=50, color="red", label="signal")

    ax.set_title(title)
    ax.grid(ls="--", alpha=0.4)
    ax.legend()

    # === crosshair ===
    x_dates = mdates.date2num(s.index.to_pydatetime())
    vline = ax.axvline(x_dates[0], ls="--", color="gray", alpha=0.7)
    hline = ax.axhline(float(s.iloc[0]), ls="--", color="gray", alpha=0.7)

    annot = ax.annotate("", xy=(0,0), xytext=(15,15),
                        textcoords="offset points",
                        bbox=dict(boxstyle="round", fc="w"))
    annot.set_visible(False)

    def on_move(event):
        if event.inaxes != ax or event.xdata is None:
            annot.set_visible(False)
            fig.canvas.draw_idle()
            return

        x = event.xdata
        dt = mdates.num2date(x).replace(tzinfo=None)
        idx = np.argmin(np.abs(s.index.to_pydatetime() - dt))

        vline.set_xdata(x)
        hline.set_ydata(event.ydata)

        annot.xy = (s.index[idx], s.iloc[idx])
        annot.set_text(f"{s.index[idx]:%Y-%m-%d}\nvalue={s.iloc[idx]:.3f}")
        annot.set_visible(True)

        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", on_move)
    plt.tight_layout()
    plt.show()


# ============================================================
# 6. Shading 工具（NaN、Recession）
# ============================================================

def _draw_mask_spans(ax, index, mask, color="lightgray", alpha=0.35):
    in_block = False
    start = None

    for dt, flag in zip(index, mask):
        if flag and not in_block:
            in_block = True
            start = dt
        elif not flag and in_block:
            ax.axvspan(start, dt, color=color, alpha=alpha)
            in_block = False

    if in_block:
        ax.axvspan(start, index[-1], color=color, alpha=alpha)


def _draw_nan_spans(ax, index, nan_mask):
    _draw_mask_spans(ax, index, nan_mask, color="lightgray", alpha=0.3)


# ============================================================
# 7. composite 多 panel（含 crosshair + info box）
# ============================================================

def plot_signal_panels(all_signals, composite, title="Composite Panels"):

    names = list(all_signals.keys())
    all_idx = composite.index
    all_idx_np = all_idx.to_pydatetime()

    # 動態 panel 高度
    densities = [
        strict_bool_convert_series(all_signals[n].reindex(all_idx)).fillna(False).mean()
        for n in names
    ]
    panel_heights = [1.2] + [max(0.7, 0.8 + d*3) for d in densities]

    fig = plt.figure(figsize=(15, sum(panel_heights)))
    gs = fig.add_gridspec(len(panel_heights), 1, height_ratios=panel_heights)
    axes = [fig.add_subplot(gs[i, 0]) for i in range(len(panel_heights))]

    # --- composite panel ---
    ax0 = axes[0]
    comp_b = strict_bool_convert_series(composite)
    for dt in comp_b[comp_b == True].index:
        ax0.axvline(dt, color="red")
    ax0.set_title("Composite Signal")
    ax0.set_yticks([])

    # info box
    info_box = ax0.text(0.01, 0.95, "",
                        transform=ax0.transAxes,
                        va="top", ha="left",
                        bbox=dict(boxstyle="round", fc="white", alpha=0.9))
    info_box.set_visible(False)

    # --- individual panels ---
    for ax, name in zip(axes[1:], names):
        sig = strict_bool_convert_series(all_signals[name].reindex(all_idx))
        _draw_nan_spans(ax, all_idx, sig.isna())
        for dt in sig[sig == True].index:
            ax.axvline(dt, color="black")
        ax.set_ylabel(name, rotation=0, ha="right", labelpad=40)
        ax.set_yticks([])

    axes[-1].set_xlabel("date")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()

    # --- crosshair 同步 ---
    x0 = mdates.date2num(all_idx[0])
    vlines = [ax.axvline(x0, ls="--", color="gray", alpha=0.6) for ax in axes]

    def on_move(event):
        if event.inaxes not in axes or event.xdata is None:
            info_box.set_visible(False)
            fig.canvas.draw_idle()
            return

        x = event.xdata
        for v in vlines:
            v.set_xdata(x)

        dt = mdates.num2date(x).replace(tzinfo=None)
        idx = int(np.argmin(np.abs(all_idx_np - dt)))
        info_box.set_text(f"date: {all_idx[idx]:%Y-%m-%d}")
        info_box.set_visible(True)

        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", on_move)

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


# ============================================================
# 8. 加載股價 / recession
# ============================================================

def _load_index_prices():
    _, _, _, processed_dir = _get_project_paths()
    df = pd.read_parquet(processed_dir / "index_prices.parquet")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")

    if "adj_close" not in df.columns:
        raise KeyError("index_prices.parquet 需含 adj_close 欄位")

    return df


def _load_recession_series():
    _, _, raw_dir, _ = _get_project_paths()
    df = pd.read_parquet(raw_dir / "USRECQ_recission_usa.parquet")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")

    if "USRECQ" not in df.columns:
        raise KeyError("USRECQ_recission_usa.parquet 需含 USRECQ 欄位")

    return df["USRECQ"].astype(float)


def _recession_to_daily(price_index, rec_q):
    rec_q = rec_q.copy()
    rec_q.index = pd.to_datetime(rec_q.index)

    inferred = pd.infer_freq(rec_q.index)

    if inferred and inferred.startswith("Q"):
        rec_m = rec_q.resample("M").ffill()
    else:
        rec_m = rec_q.resample("M").ffill()

    rec_m.index = rec_m.index.to_period("M").to_timestamp("M")
    rec_daily = rec_m.reindex(price_index, method="ffill").fillna(0)
    return rec_daily.astype(int)


# ============================================================
# 9. 股價 + composite + recession 疊圖
# ============================================================
def plot_price_with_composite_and_recession(composite: pd.Series,
                                            title: str = "Index & Composite & Recession (log-scaled)"):

    # === 1. Load data ===
    prices = _load_index_prices()
    rec_q = _load_recession_series()

    # 使用 log-price
    prices = prices.copy()
    prices["log_price"] = np.log(prices["adj_close"])

    # recession → daily mask
    rec_daily = _recession_to_daily(prices.index, rec_q)
    rec_mask = rec_daily >= 0.5

    # composite → month-end
    comp = composite.copy()
    comp.index = comp.index.to_period("M").to_timestamp("M")
    comp = comp[~comp.index.duplicated(keep="last")]

    # 僅保留落在價格期間內的 composite
    comp = comp[(comp.index >= prices.index.min()) & (comp.index <= prices.index.max())]

    # === 2. Make figure ===
    fig, ax = plt.subplots(figsize=(15, 6))

    # --- 股價（log）---
    ax.plot(prices.index, prices["log_price"], label="log(adj_close)", color="steelblue", zorder=2)

    # --- recession shading ---
    _draw_mask_spans(ax, prices.index, rec_mask, color="lightgray", alpha=0.35)

    # --- Composite vertical lines ---
    first = True
    for dt in comp[comp == True].index:
        ax.axvline(dt, color="red", lw=1.4, zorder=3,
                   label="Composite" if first else None)
        first = False

    # === Title, labels ===
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("date")
    ax.set_ylabel("log(adj_close)")
    ax.grid(ls="--", alpha=0.3)
    ax.legend()

    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()

    # ============================================================
    # === 3. Global Crosshair (十字線) + tooltip ===
    # ============================================================

    # 初始化十字線
    vline = ax.axvline(prices.index[0], ls="--", color="gray", alpha=0.7)
    hline = ax.axhline(prices["log_price"].iloc[0], ls="--", color="gray", alpha=0.7)

    # tooltip 註解
    annot = ax.annotate(
        "",
        xy=(0, 0),
        xytext=(15, 15),
        textcoords="offset points",
        bbox=dict(boxstyle="round", fc="white", alpha=0.9),
    )
    annot.set_visible(False)

    prices_np_time = prices.index.to_pydatetime()
    prices_np_val = prices["log_price"].values

    def on_move(event):
        if event.inaxes != ax or event.xdata is None:
            annot.set_visible(False)
            fig.canvas.draw_idle()
            return

        # --- 找最近的日期 index ---
        dt = mdates.num2date(event.xdata).replace(tzinfo=None)
        idx = int(np.argmin(np.abs(prices_np_time - dt)))

        nearest_t = prices.index[idx]
        nearest_v = prices_np_val[idx]

        # 更新十字線
        vline.set_xdata(nearest_t)
        hline.set_ydata(nearest_v)

        # 更新 tooltip
        annot.xy = (nearest_t, nearest_v)
        annot.set_text(f"{nearest_t:%Y-%m-%d}\nlogP={nearest_v:.4f}")
        annot.set_visible(True)

        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", on_move)

    plt.tight_layout()
    plt.show()

# ============================================================
# 10. 批次入口
# ============================================================

def plot_regime_series_batch(plot_items, threshold=0.5, debug=True):

    all_signals = {}

    for item in plot_items:
        name = item["name"]
        s = item["series"]
        raw_turn = item["raw_turning"]
        sig = item["signal"]

        plot_raw_with_signal(s, raw_turn, sig, name)

        freq = item.get("freq", None)
        sig_m = unify_signal_frequency(sig, freq)
        all_signals[name] = sig_m

    # composite
    composite, ratio, df_matrix = build_composite_signal(all_signals, threshold)

    plot_signal_panels(all_signals, composite)

    try:
        plot_price_with_composite_and_recession(composite)
    except Exception as e:
        print(f"⚠️ 股價疊圖失敗：{e}")

    df = df_matrix.copy()
    df["ratio"] = ratio
    df["composite"] = composite

    return df


# ============================================================
# 11. 多序列一般繪圖（對應 interactive_plot）
# ============================================================

def _load_recession_series_monthly():
    """載入衰退（月頻）供一般多序列圖使用"""
    try:
        _, _, raw_dir, _ = _get_project_paths()
        df = pd.read_parquet(raw_dir / "USRECQ_recission_usa.parquet")
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").set_index("date")

        # USRECQ 本身是季 → 月頻
        rec = df["USRECQ"].astype(float).resample("M").ffill()
        rec.index = rec.index.to_period("M").to_timestamp()
        return rec
    except Exception as e:
        print(f"⚠️ 無法載入衰退資料：{e}")
        return None

# ============================================================
# 12. 強化版 Multi-Series Plot（含方向鍵跳月）
# ============================================================
# ============================================================
# 12. 強化版 Multi-Series Plot v5（含 INDEX + 動態起始時間）
# ============================================================

def plot_multi_series(
    files,
    series_cols=None,
    labels=None,
    title="Interactive Plot",
    start_date=None,
    end_date=None,
    show_recession=True,
    clip_extremes=False,
    standardize=False,
    log_scale=False,
    clip_to_shortest=True,
):
    """
    強化版 multi-series plot v5：
      ✔ 支援 "__INDEX__" → S&P 500 (log)，固定畫在最右邊 y 軸
      ✔ 先裁切後再決定 xlim，圖的起始時間會跟著資料改變
      ✔ 每條線都有自己的 y 軸（自動錯位）
      ✔ 十字線（垂直 + 跨 figure 的水平）+ tooltip（含 index）
      ✔ recession shading 依裁切後的 xmin ~ xmax
    """

    # --------------------------------------------------------
    # 1. 準備 entries：一般 series + index series
    # --------------------------------------------------------
    entries = []          # list of (df, col, label, is_index)
    index_requested = False

    n_files = len(files)
    series_cols = series_cols or [None] * n_files
    labels = labels or [None] * n_files

    # 先處理一般檔案（排除 __INDEX__）
    for f, col_hint, label_hint in zip(files, series_cols, labels):
        if f == "__INDEX__":
            index_requested = True
            continue

        if not os.path.exists(f):
            print(f"⚠️ 找不到檔案：{f}")
            continue

        df = pd.read_parquet(f)
        if "date" not in df.columns:
            print(f"⚠️ 檔案 {f} 缺少 'date' 欄位，略過")
            continue

        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")

        if col_hint and col_hint in df.columns:
            col = col_hint
        else:
            num_cols = df.select_dtypes(include="number").columns.tolist()
            if not num_cols:
                print(f"⚠️ 檔案 {f} 無數值欄位，略過")
                continue
            col = num_cols[0]

        label = label_hint or col
        entries.append((df, col, label, False))

    # 再處理 index：永遠放在最後 → 最右邊 y 軸
    if index_requested:
        try:
            idx_df = _load_index_prices().reset_index()
        except Exception as e:
            print(f"⚠️ 載入 index_prices 失敗：{e}")
        else:
            idx_df = idx_df.sort_values("date")
            idx_df["log_price"] = np.log(idx_df["adj_close"])
            entries.append(
                (idx_df[["date", "log_price"]], "log_price", "S&P 500 (log)", True)
            )

    if not entries:
        print("❌ 沒有任何可繪製的序列")
        return

    # --------------------------------------------------------
    # 2. 自動決定裁切區間（clip_to_shortest）
    # --------------------------------------------------------
    if clip_to_shortest and start_date is None and end_date is None:
        starts = [e[0]["date"].min() for e in entries]
        ends = [e[0]["date"].max() for e in entries]
        latest_start = max(starts)
        earliest_end = min(ends)
        start_ts = latest_start
        end_ts = earliest_end
        print(f"📅 自動裁切期間：{start_ts.date()} ~ {end_ts.date()}")
    else:
        start_ts = _to_ts(start_date) if start_date is not None else None
        end_ts = _to_ts(end_date) if end_date is not None else None

    # --------------------------------------------------------
    # 3. 畫圖本體
    # --------------------------------------------------------
    fig, ax0 = plt.subplots(figsize=(13, 6))
    axes = [ax0]

    n_series = len(entries)
    colors = cm.get_cmap("tab10", n_series)

    plotted_dates = []  # 真正有畫出來的所有日期（裁切後）

    for i, (df_raw, col, label, is_index) in enumerate(entries):
        df = df_raw.copy()

        # 裁切
        if start_ts is not None:
            df = df[df["date"] >= start_ts]
        if end_ts is not None:
            df = df[df["date"] <= end_ts]

        if df.empty:
            print(f"⚠️ 序列 {label} 在裁切後沒有資料，略過")
            continue

        plotted_dates.extend(df["date"].tolist())

        # y 軸：第一條用左邊，其餘 twin x 在右邊，依序錯位
        ax = ax0 if i == 0 else ax0.twinx()
        if i > 0:
            ax.spines["right"].set_position(("axes", 1 + (i - 1) * 0.12))
        axes.append(ax)

        # per-column 標準化 / log / clip
        s = df[col].astype(float)

        # log_scale（排除 index：index 已經是 log_price）
        apply_log = (
            (log_scale is True)
            or (isinstance(log_scale, list) and col in log_scale)
        )
        if apply_log and not is_index:
            if (s <= 0).any():
                print(f"⚠️ {label} 含非正值，無法 log，略過 log_scale")
            else:
                s = np.log(s)
                print(f"🔍 {label} log-scale 啟用")

        # standardize
        apply_std = (
            (standardize is True)
            or (isinstance(standardize, list) and col in standardize)
        )
        if apply_std:
            if s.std() == 0:
                print(f"⚠️ {label} 標準差為 0，略過標準化")
            else:
                s = (s - s.mean()) / s.std()
                print(f"📏 {label} 已標準化")

        # clip_extremes
        apply_clip = (
            (clip_extremes is True)
            or (isinstance(clip_extremes, list) and col in clip_extremes)
        )
        if apply_clip:
            q1, q99 = s.quantile(0.01), s.quantile(0.99)
            s = s.clip(q1, q99)
            print(f"✂️ {label} 1%–99% 裁切啟用")

        color = colors(i)
        ax.plot(df["date"], s.values, lw=1.8, color=color, label=label)
        ax.set_ylabel(label, color=color)
        ax.tick_params(axis="y", colors=color)

    if not plotted_dates:
        print("❌ 所有序列在裁切後皆為空")
        return

    # --------------------------------------------------------
    # 4. 根據實際畫出的資料設定 xlim & recession shading
    # --------------------------------------------------------
    xmin = min(plotted_dates)
    xmax = max(plotted_dates)
    ax0.set_xlim(xmin, xmax)

    if show_recession:
        add_recession_shading(ax0, start_date=xmin, end_date=xmax)

    # --------------------------------------------------------
    # 5. 十字線 + tooltip（含所有 series）
    # --------------------------------------------------------
    vline = ax0.axvline(np.nan, color="gray", lw=1, ls="--", alpha=0.8)
    vline.set_visible(False)

    hline = Line2D(
        [0, 1],
        [0, 0],
        transform=fig.transFigure,
        color="gray",
        lw=1,
        ls="--",
        alpha=0.8,
    )
    hline.set_visible(False)
    fig.add_artist(hline)

    annotation = ax0.annotate(
        "",
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(8, -8),
        textcoords="offset points",
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.9),
    )
    annotation.set_visible(False)

    # 全部實際日期（去重，排序），給十字線 snapping + 方向鍵使用
    unique_dates = sorted(set(plotted_dates))
    unique_dates_num = mdates.date2num(unique_dates)
    last_idx = None  # 記住目前所在 index

    def update_crosshair(x_num, y_data_ax):
        """根據 x_num 更新十字線與 tooltip"""
        nonlocal last_idx

        # 對齊到最近的實際日期
        idx = int(np.argmin(np.abs(unique_dates_num - x_num)))
        last_idx = idx
        nearest_date = unique_dates[idx]
        nearest_num = unique_dates_num[idx]

        vline.set_xdata(nearest_num)
        vline.set_visible(True)

        # 水平線：跨 figure
        y_disp = y_data_ax.transData.transform((0, y_data_ax.get_ylim()[0]))
        y_fig = fig.transFigure.inverted().transform(y_disp)[1]
        hline.set_ydata([y_fig, y_fig])
        hline.set_visible(True)

        # tooltip：列出所有線當日值
        text_lines = [nearest_date.strftime("%Y-%m-%d")]
        for ax in axes:
            for line in ax.get_lines():
                label = line.get_label()
                if label.startswith("_"):
                    continue
                xs = line.get_xdata()
                ys = line.get_ydata()
                xs_num = mdates.date2num(xs)
                j = np.argmin(np.abs(xs_num - nearest_num))
                val = ys[j]
                text_lines.append(f"{label}: {val:,.2f}")

        annotation.set_text("\n".join(text_lines))
        annotation.set_visible(True)

    def on_mouse_move(event):
        if not event.inaxes or event.xdata is None:
            vline.set_visible(False)
            hline.set_visible(False)
            annotation.set_visible(False)
            fig.canvas.draw_idle()
            return

        update_crosshair(event.xdata, event.inaxes)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", on_mouse_move)

    # --------------------------------------------------------
    # 6. 方向鍵 ← → 根據 unique_dates 跳動
    # --------------------------------------------------------
    def on_key(event):
        nonlocal last_idx
        if last_idx is None:
            return

        if event.key == "left":
            last_idx = max(0, last_idx - 1)
        elif event.key == "right":
            last_idx = min(len(unique_dates) - 1, last_idx + 1)
        else:
            return

        x_num = unique_dates_num[last_idx]
        # 用主要軸作為 ydata 座標系
        update_crosshair(x_num, ax0)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("key_press_event", on_key)

    # --------------------------------------------------------
    # 7. 外觀設定
    # --------------------------------------------------------
    ax0.set_title(title, fontsize=15)
    ax0.set_xlabel("Date")
    ax0.xaxis.set_major_locator(mdates.YearLocator(5))
    ax0.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax0.grid(ls="--", alpha=0.3)

    plt.tight_layout()
    plt.show()
