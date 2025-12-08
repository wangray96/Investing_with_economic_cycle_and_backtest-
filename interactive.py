import json
import pandas as pd
from pathlib import Path
import econdata_test.plotter as plotter


def interactive_plot(base_dir="data"):
    """互動式建立繪圖設定，並可儲存成 JSON"""
    # === 🔍 排除 archive 目錄 ===
    parquet_files = [
        f for f in Path(base_dir).rglob("*.parquet")
        if "archive" not in f.parts
    ]
    if not parquet_files:
        print(f"❌ 未找到 parquet 檔案於：{base_dir}")
        return

    print("\n📂 可用資料檔案：")
    for i, f in enumerate(parquet_files):
        print(f"[{i}] {f.relative_to(base_dir)}")

    # === 選擇檔案 ===
    user_input = input("\n👉 請輸入要繪圖的檔案編號（可多選，用逗號分隔）：").strip()
    selected_idx = [int(i) for i in user_input.split(",") if i.strip().isdigit()]
    selected_files = [parquet_files[i] for i in selected_idx]

    # === 選擇欄位 ===
    files, series_cols, labels = [], [], []
    for f in selected_files:
        df = pd.read_parquet(f)
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        print(f"\n📊 檔案：{f.name}")
        for j, c in enumerate(numeric_cols):
            print(f"   [{j}] {c}")

        col_input = input(f"👉 輸入欄位編號（可多選，用逗號分隔，檔案：{f.name}）：").strip()
        col_idx_list = [int(i) for i in col_input.split(",") if i.strip().isdigit()]

        for col_idx in col_idx_list:
            col = numeric_cols[col_idx]
            label = input(f"📝 圖例名稱（預設：{col}）：").strip() or col
            files.append(str(f))
            series_cols.append(col)
            labels.append(label)
    # === LOG, CLIP, STANDARDIZE 選項 ===
    print("\n📐 可用欄位：")
    for i, col in enumerate(series_cols):
        print(f"[{i}] {col}")

    # === 是否顯示衰退 ===
    show_recession = input("\n🌫️ 顯示衰退區間？(Y/n)：").lower() != "n"

    # ==== LOG 選項 ====
    log_scale_choice = input("\n📐 要對某些欄位做 log-scale 嗎？(y/N)：").lower().startswith("y")
    if log_scale_choice:
        log_input = input("👉 輸入要做 log 的欄位（逗號分隔，預設無）：").strip()
        log_idx_list = [int(i) for i in log_input.split(",") if i.strip().isdigit()]
        log_scale = [series_cols[i] for i in log_idx_list]
    else:
        log_scale = []

    # ==== CLIP EXTREMES 選項 ====
    clip_choice = input("\n✂️ 要對某些欄位裁切極值嗎？(y/N)：").lower().startswith("y")
    if clip_choice:
        clip_input = input("👉 輸入要裁切極值的欄位（逗號分隔，預設無）：").strip()
        clip_idx_list = [int(i) for i in clip_input.split(",") if i.strip().isdigit()]
        clip_extremes = [series_cols[i] for i in clip_idx_list]
    else:
        clip_extremes = []

    # ==== STANDARDIZE 選項 ====
    standardize_choice = input("\n📏 要對某些欄位標準化嗎？(y/N)：").lower().startswith("y")
    if standardize_choice:
        st_input = input("👉 輸入要標準化的欄位（逗號分隔，預設無）：").strip()
        st_idx_list = [int(i) for i in st_input.split(",") if i.strip().isdigit()]
        standardize = [series_cols[i] for i in st_idx_list]
    else:
        standardize = []

    # === 圖表標題 ===
    title = input("\n🖋️ 圖表標題：").strip() or "Interactive Plot"

    # === 呼叫繪圖 ===
    plot_success = False
    try:
        plotter.plot_multi_series(
            files=files,
            series_cols=series_cols,
            labels=labels,
            title=title,
            log_scale=log_scale,
            show_recession=show_recession,
            clip_extremes=clip_extremes,
            standardize=standardize
        )
        plot_success = True
    except Exception as e:
        print(f"\n⚠️ 繪圖過程發生錯誤：{e}")
        print("⚠️ 將略過圖形顯示，但仍可選擇是否儲存設定。")

        # === 儲存設定（無論繪圖成功與否都會詢問） ===
    save = input("\n💾 是否儲存此設定？(y/N)：").lower().startswith("y")
    if save:
        config_dir = Path("config")
        config_dir.mkdir(exist_ok=True)
        name = input("📁 輸入設定名稱（不含副檔名）：").strip()
        cfg = dict(
            files=files,
            series_cols=series_cols,
            labels=labels,
            title=title,
            log_scale=log_scale,  # *** 用 list 儲存 ***
            show_recession=show_recession,
            clip_extremes=clip_extremes,
            standardize=standardize
        )
        with open(config_dir / f"{name}.json", "w") as f:
            json.dump(cfg, f, indent=4)
        print(f"✅ 已儲存設定：config/{name}.json")

    if plot_success:
        print("\n✅ 繪圖完成並已顯示！")
    else:
        print("\n⚠️ 繪圖未完成，但設定已建立（如有儲存）。")

