import sys
import logging

from econdata_test import fetch_fred_series
from econdata_test.data_manager import (
    save_and_update_catalog,
    update_data_catalog,
    auto_refresh_outdated_data,
    close_logger,
)
import econdata_test.interactive as inter
import econdata_test.config_loader as loader
# from econdata_test.cycle_interactive import run_cycle_interactive
from econdata_test.cycle_interactive_new import run_regime_menu


# === 模式 1️⃣：抓取資料 ===
def run_fetch_mode():
    try:
        # === 使用者輸入 FRED 代號與說明 ===
        series_id = input("請輸入 FRED 指標代號（例如 GDPC1, UNRATE, CPIAUCSL）：").strip().upper()
        description = input("請輸入簡短說明（例如 real_gdp, unemployment_rate）：").strip()
        # === 是否計算變化率（可複選） ===
        print("""
        📈 請選擇要計算的變化率（可複選，用逗號分隔）：
          [1] 年增率 YoY（%）
          [2] 季增率 QoQ（%）
          [3] 月增率 MoM（%）
          [4] 年化增率 SAAR（%）
          [5] 變化量 Δ（例如新增就業人數）
          [0] 不計算（僅原始值）
        """)

        mode_input = input("👉 輸入選項代號（可多選，如 1,4,5）：").strip()
        modes = [m.strip() for m in mode_input.split(",") if m.strip().isdigit()]

        add_yoy = "1" in modes
        add_qoq = "2" in modes
        add_mom = "3" in modes
        add_saar = "4" in modes
        add_delta = "5" in modes

        if not any([add_yoy, add_qoq, add_mom, add_saar,add_delta]):
            print("ℹ️ 不進行變化率計算。")
        else:
            print("✅ 將計算以下變化率：")
            if add_yoy: print("  ▪ 年增率 YoY")
            if add_qoq: print("  ▪ 季增率 QoQ")
            if add_mom: print("  ▪ 月增率 MoM")
            if add_saar: print("  ▪ 年化增率 SAAR")
            if add_delta: print("  ▪ 變化量 Δ（新增值）")

        # === 是否允許覆蓋舊檔 ===
        overwrite_input = input("若檔案存在，是否覆蓋？(y/n, 預設: n)：").strip().lower()
        overwrite = (overwrite_input in ["y", "yes", "true"])

        # === 抓取資料 ===
        print(f"\n📡 正在抓取 {series_id} ...")
        df = fetch_fred_series(
            series_id,
            start_date="1940-01-01",
            add_yoy=add_yoy,
            add_qoq=add_qoq,
            add_mom=add_mom,
            add_saar=add_saar,
            add_delta=add_delta,
        )

        # === 儲存並更新 catalog ===
        save_and_update_catalog(df, series_id, description=description, overwrite=overwrite)
        print(f"✅ 已儲存 {series_id} 為 parquet 並更新 catalog。")

    except Exception as e:
        print(f"❌ 抓取或儲存失敗：{e}")

    finally:
        close_logger()
        sys.exit(0)


# === 模式 2️⃣：更新 catalog ===
def run_update_mode():
    try:
        print("🧾 開始更新 data catalog ...")
        update_data_catalog()
        print("✅ 已完成 catalog 更新。")

    except Exception as e:
        print(f"❌ 更新 catalog 失敗：{e}")

    finally:
        close_logger()
        sys.exit(0)


# === 模式 3️⃣：自動刷新過期資料 ===
def run_refresh_mode():
    try:
        days = input("請輸入過期天數閾值（預設 30）：").strip()
        days = int(days) if days else 30

        print(f"🔁 開始自動刷新超過 {days} 天未更新的資料 ...")
        auto_refresh_outdated_data(days_threshold=days)
        print("✅ 已完成自動刷新。")

    except Exception as e:
        print(f"❌ 自動刷新失敗：{e}")

    finally:
        close_logger()
        sys.exit(0)


# === 模式 4️⃣：繪圖模式（互動 + 命令列兩用） ===
def run_plot_mode(args=None):
    """
    可互動或用命令列參數執行：
    - python main.py --new
    - python main.py --config macro_trend
    - python main.py --batch macro1 macro2 macro3
    """
    try:
        # === 命令列模式 ===
        if args:
            cmd = args[0]
            if cmd == "--new":
                inter.interactive_plot("data")
            elif cmd == "--config" and len(args) >= 2:
                loader.run_from_config(args[1])
            elif cmd == "--batch" and len(args) >= 2:
                loader.run_from_config(args[1:])
            else:
                print("""
使用方式：
  python main.py --new                互動式建立新圖表設定
  python main.py --config <name>      使用單一設定檔繪圖
  python main.py --batch <n1> <n2>    一次繪製多個設定檔
                """)
            return

        # === 互動模式 ===
        print("""
🎨 請選擇繪圖模式：
  [1] 🧩 建立新圖表設定（互動模式）
  [2] 🗂️ 使用單一設定檔繪圖
  [3] 📦 批次繪製多個設定檔
        """)
        choice = input("輸入選項代號（1/2/3）：").strip()

        if choice == "1":
            inter.interactive_plot("data")
        elif choice == "2":
            cfg = input("輸入設定檔名稱（不含 .json）：").strip()
            loader.run_from_config(cfg)
        elif choice == "3":
            cfgs = input("輸入多個設定檔名稱（以空白分隔）：").strip().split()
            loader.run_from_config(cfgs)
        else:
            print("❌ 無效選項，程式結束。")

    except Exception as e:
        print(f"❌ 繪圖過程發生錯誤：{e}")

    finally:
        close_logger()
        sys.exit(0)


# === 模式 5️⃣：經濟週期判斷（新版 Mode 5） ===
def run_cycle_mode():
    try:
        run_regime_menu()
    except Exception as e:
        print(f"❌ 經濟週期判斷模式發生錯誤：{e}")


# === 主選單 ===
def main():
    args = sys.argv[1:]

    if args and args[0].startswith("--"):
        run_plot_mode(args)
        return

    print("""
==============================
📊 EconData Manager 主控選單
==============================
[1] 📈 抓取並儲存新 FRED 資料
[2] 🧾 更新 data catalog
[3] 🔁 自動刷新過期資料
[4] 🎨 進入繪圖模式
[5] 🔍 經濟週期判斷（Mode 5）
[0] ❌ 結束程式
==============================
""")

    choice = input("請選擇功能：").strip()

    if choice == "1":
        run_fetch_mode()
    elif choice == "2":
        run_update_mode()
    elif choice == "3":
        run_refresh_mode()
    elif choice == "4":
        run_plot_mode()
    elif choice == "5":
        run_cycle_mode()
    elif choice == "0":
        print("👋 已結束程式。")
        sys.exit(0)
    else:
        print("⚠️ 無效輸入。")
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n🛑 使用者中止程式，安全退出。")
        close_logger()
        sys.exit(0)
