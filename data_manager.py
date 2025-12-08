# econdata_test/data_manager.py
import os
import pandas as pd
import datetime
import shutil
from pathlib import Path
from fredapi import Fred
from filelock import FileLock
import logging


# === 全域設定 ===
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw"
CATALOG_PATH = BASE_DIR / "data" / "data_catalog.csv"
ARCHIVE_DIR = DATA_DIR / "archive"
LOCK_PATH = BASE_DIR / "data" / ".data_catalog.lock"
LOG_PATH = BASE_DIR / "data" / "update_log.txt"

# === Logging 設定 ===
logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    encoding="utf-8"
)


def update_data_catalog():
    """
        掃描 data/raw 下的所有 parquet，更新 data_catalog.csv。
        - 使用 filelock 防止多進程衝突
        - 比對舊版 catalog，列出 新增 / 修改 / 移除 的檔案
        - 自動偵測 frequency（Hybrid法）與季調資訊
        - 只有在有變動時才覆蓋 catalog
        """
    lock = FileLock(LOCK_PATH, timeout=10)
    with lock:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        files = list(DATA_DIR.glob("*.parquet"))

        if not files:
            print("⚠️ 未發現 parquet 檔案可更新。")
            logging.warning("未發現 parquet 檔案可更新。")
            return

        # === 讀取舊的 catalog（若有）===
        if CATALOG_PATH.exists():
            try:
                old_catalog = pd.read_csv(CATALOG_PATH)
            except Exception as e:
                print(f"⚠️ 舊版 catalog 讀取失敗：{e}")
                logging.error(f"舊版 catalog 讀取失敗：{e}")
                old_catalog = pd.DataFrame(columns=["file_name"])
        else:
            old_catalog = pd.DataFrame(columns=["file_name"])

    # === 生成新的 catalog metadata ===
    records = []
    for file in files:
        try:
            df = pd.read_parquet(file)
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["date"])
            last_modified = datetime.datetime.fromtimestamp(file.stat().st_mtime)
            start, end = df["date"].min(), df["date"].max()
            columns = ",".join(df.columns)

            # === 自動偵測資料頻率（Hybrid 法） ===
            try:
                inferred = pd.infer_freq(df["date"].sort_values())
                if inferred:
                    freq_map = {
                        "D": "Daily", "B": "Business Daily",
                        "W": "Weekly", "M": "Monthly", "MS": "Monthly",
                        "Q": "Quarterly", "QS": "Quarterly",
                        "A": "Yearly", "AS": "Yearly"
                    }
                    freq = freq_map.get(inferred[:1], "Irregular")
                else:
                    deltas = df["date"].sort_values().diff().dropna().dt.days
                    if len(deltas) < 2:
                        freq = "Unknown"
                    elif deltas.std() / deltas.mean() > 0.3:
                        freq = "Irregular"
                    else:
                        mean_gap = deltas.mean()
                        if mean_gap <= 2:
                            freq = "Daily"
                        elif mean_gap <= 8:
                            freq = "Weekly"
                        elif mean_gap <= 32:
                            freq = "Monthly"
                        elif mean_gap <= 100:
                            freq = "Quarterly"
                        elif mean_gap <= 370:
                            freq = "Yearly"
                        else:
                            freq = "Irregular"
            except Exception:
                freq = "Error"

            # === 狀態標記 ===
            days_since_update = (datetime.datetime.now() - last_modified).days
            status = "OK"
            if days_since_update > 30:
                status = "Outdated"
            if df.isna().sum().sum() > 0:
                status = "Has NaN"

            # === 新增紀錄 ===
            records.append({
                "file_name": file.name,
                "series_id": df.columns[1] if len(df.columns) > 1 else None,
                "n_rows": len(df),
                "start_date": start,
                "end_date": end,
                "last_updated": last_modified.strftime("%Y-%m-%d"),
                "days_since_update": days_since_update,
                "status": status,
                "frequency": freq,
                "columns": columns,
            })
        except Exception as e:
            logging.error(f"讀取 {file.name} 錯誤：{e}")
            records.append({
                "file_name": file.name,
                "series_id": None,
                "n_rows": 0,
                "start_date": None,
                "end_date": None,
                "last_updated": None,
                "days_since_update": None,
                "status": f"Error: {e}",
                "frequency": "Error",
                "columns": "",
            })

    new_catalog = pd.DataFrame(records)

    # === 差異比對 ===
    old_files = set(old_catalog["file_name"])
    new_files = set(new_catalog["file_name"])

    added = sorted(list(new_files - old_files))
    removed = sorted(list(old_files - new_files))
    changed = []

    for _, row in new_catalog.iterrows():
        old_row = old_catalog[old_catalog["file_name"] == row["file_name"]]
        if not old_row.empty:
            if (
                int(row["n_rows"]) != int(old_row["n_rows"].values[0])
                or row["columns"] != old_row["columns"].values[0]
            ):
                changed.append(row["file_name"])

    # === 輸出差異報告 ===
    print("\n📊 Catalog 差異報告")
    print(f"🟢 新增檔案：{len(added)} {'→ ' + ', '.join(added) if added else ''}")
    print(f"🔵 修改檔案：{len(changed)} {'→ ' + ', '.join(changed) if changed else ''}")
    print(f"🔴 移除檔案：{len(removed)} {'→ ' + ', '.join(removed) if removed else ''}")
    print(f"⚪ 未變動檔案：{len(new_catalog) - len(added) - len(changed)}")

    logging.info(f"Catalog 差異：新增 {len(added)}，修改 {len(changed)}，刪除 {len(removed)}")

    # === 若無變動則不覆蓋 CSV ===
    if not added and not removed and not changed:
        print("🟢 無變動，略過覆蓋。")
        logging.info("Catalog 無變動，未重新寫入。")
        return new_catalog

    # === 覆蓋寫入新版本 ===
    new_catalog.to_csv(CATALOG_PATH, index=False)
    print(f"✅ 已更新資料目錄，共 {len(new_catalog)} 筆。")
    logging.info(f"✅ 已更新資料目錄，共 {len(new_catalog)} 筆。")

    return new_catalog


def auto_refresh_outdated_data(days_threshold: int = 30):
    """
    自動檢查 data_catalog.csv，重抓過期資料並更新。
    - 備份舊 parquet 至 archive/
    - 重新抓取最新 FRED 數據
    - 更新後自動執行 update_data_catalog()
    """
    lock = FileLock(LOCK_PATH, timeout=5)
    with lock:
        if not CATALOG_PATH.exists():
            print("❌ 找不到 data_catalog.csv，請先執行 update_data_catalog()。")
            logging.error("找不到 data_catalog.csv，請先執行 update_data_catalog()。")
            return

    catalog = pd.read_csv(CATALOG_PATH)
    catalog["days_since_update"] = (
        pd.Timestamp.now() - pd.to_datetime(catalog["last_updated"])
    ).dt.days

    outdated = catalog[
        (catalog["days_since_update"] > days_threshold)
        | (catalog["status"].str.contains("Outdated", na=False))
    ]

    if outdated.empty:
        print("✅ 沒有過期資料，catalog 為最新狀態。")
        logging.info("沒有過期資料，catalog 為最新狀態。")
        return

    print(f"🔄 偵測到 {len(outdated)} 個過期檔案，開始重抓...")
    logging.info(f"偵測到 {len(outdated)} 個過期檔案，開始重抓...")

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    fred = Fred(api_key=os.getenv("FRED_API_KEY"))

    success, failed = [], []

    for _, row in outdated.iterrows():
        file_path = DATA_DIR / row["file_name"]
        series_id = row["series_id"]

        if not series_id or pd.isna(series_id):
            print(f"⚠️ {file_path.name} 缺少 series_id，略過。")
            logging.warning(f"{file_path.name} 缺少 series_id，略過。")
            continue

        # 備份舊檔案
        if file_path.exists():
            backup_name = f"{file_path.stem}_{datetime.date.today()}.parquet"
            shutil.copy(file_path, ARCHIVE_DIR / backup_name)
            print(f"💾 備份 {file_path.name} → {backup_name}")
            logging.info(f"備份 {file_path.name} → {backup_name}")

        # 嘗試重新抓取
        try:
            series = fred.get_series(series_id, observation_start="1947-01-01")
            df = series.to_frame(name=series_id)
            df.index.name = "date"
            df.reset_index(inplace=True)
            df["date"] = pd.to_datetime(df["date"])
            df[f"{series_id}_yoy"] = df[series_id].pct_change(periods=4) * 100
            df.to_parquet(file_path, index=False)
            print(f"✅ 已重抓 {series_id}")
            logging.info(f"已重抓 {series_id}")
            success.append(series_id)
        except Exception as e:
            print(f"❌ 抓取失敗 {series_id}: {e}")
            logging.error(f"抓取失敗 {series_id}: {e}")
            failed.append(series_id)

    update_data_catalog()
    print("\n📋 自動更新完成報告：")
    print(f"✅ 成功更新 {len(success)} 筆：{success}")
    print(f"❌ 失敗 {len(failed)} 筆：{failed if failed else '無'}")
    logging.info(f"自動更新完成，成功 {len(success)} 筆，失敗 {len(failed)} 筆。")


def save_and_update_catalog(df, series_id, description=None, overwrite=False):
    """
    儲存 parquet 並自動更新 catalog（含 filelock + logging + 自動備份）。
    適用於正式資料（FRED、Index、Macro）。

    參數：
    ----------
    df : DataFrame
        要儲存的資料。
    series_id : str
        指標代號（自動作為檔名）。
    overwrite : bool
        是否允許覆蓋同名 parquet，預設 False（會自動備份舊檔）。
    """
    if description:
        filename = f"{series_id}_{description}.parquet"
    else:
        filename = f"{series_id}.parquet"

    save_path = DATA_DIR / filename
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    lock = FileLock(LOCK_PATH, timeout=5)
    with lock:
        # === 1️⃣ 若檔案已存在，先備份舊版本 ===
        if save_path.exists():
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = ARCHIVE_DIR / f"{series_id}_{timestamp}.parquet"

            if overwrite:
                shutil.copy(save_path, backup_path)
                print(f"🗃️ 已備份舊檔 → {backup_path}")
                logging.info(f"已備份舊檔：{backup_path}")
            else:
                print(f"⚠️ 檔案已存在：{save_path}，未設定 overwrite=True。略過儲存。")
                logging.warning(f"略過儲存（未設定 overwrite=True）：{save_path}")
                return

        # === 2️⃣ 儲存新 parquet ===
        df.to_parquet(save_path, index=False)
        print(f"💾 已儲存資料至 {save_path}")
        logging.info(f"已儲存 parquet 檔：{save_path}")

        # === 3️⃣ 自動更新 catalog ===
        try:
            update_data_catalog()
            print(f"📘 已更新 data catalog。")
            logging.info(f"已更新 data catalog：{save_path.name}")
        except Exception as e:
            print(f"⚠️ 更新 data catalog 失敗：{e}")
            logging.error(f"更新 data catalog 失敗：{e}")


def close_logger():
    """
    強制釋放所有 logging handler，避免檔案鎖卡住。
    在主程式結尾呼叫，例如：
        from econdata_test.data_manager import close_logger
        close_logger()
    """
    handlers = logging.root.handlers[:]
    for handler in handlers:
        try:
            handler.flush()
            handler.close()
        except Exception:
            pass
        logging.root.removeHandler(handler)
    print("🧩 Logging handler 已釋放完畢。")



# def save_parquet_simple(df: pd.DataFrame, path: str):
#     """
#     僅儲存 parquet，不進行任何 log、鎖定、catalog 更新。
#     適用於臨時合併資料、中間分析結果、短期保留檔。
#     """
#     path = Path(path)
#     path.parent.mkdir(parents=True, exist_ok=True)
#     df.to_parquet(path, index=False)
#     print(f"💾 已儲存暫存資料：{path}")
#     print(f"⚠️ 已儲存暫存資料：{path}（未記錄至 catalog）")

