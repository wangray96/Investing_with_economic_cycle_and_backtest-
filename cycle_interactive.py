
# from __future__ import annotations
#
# from pathlib import Path
# from typing import Dict, List, Tuple
# import json
#
# import numpy as np
# import pandas as pd
#
# from .plotter import plot_regime_series_batch
#
#
# # ============================================================
# # 0. Phase 標註區間
# # ============================================================
#
# PHASE_RANGES: Dict[str, List[Tuple[str, str]]] = {
#     "recovery": [
#         ("1949-01-01", "1951-01-01"),
#         ("1953-06-01", "1956-06-01"),
#         ("1957-05-01", "1959-05-01"),
#         ("1960-06-01", "1962-06-01"),
#         ("1970-01-01", "1973-01-01"),
#         ("1973-11-01", "1976-09-01"),
#         ("1979-03-01", "1981-01-01"),
#         ("1981-01-01", "1984-01-01"),
#         ("1988-11-01", "1992-04-01"),
#         ("2000-03-01", "2003-04-01"),
#         ("2007-08-01", "2010-06-01"),
#         ("2017-09-01", "2021-04-01"),
#     ],
#     "expansion": [],
#     "boom": [],
#     "recession": [],
# }
#
#
# # ============================================================
# # 0-A. 共用路徑工具
# # ============================================================
#
# def _get_paths():
#     root = Path(__file__).resolve().parents[1]
#     data_dir = root / "data"
#     raw_dir = data_dir / "raw"
#     processed_dir = data_dir / "processed"
#     config_dir = root / "config" / "auto_tuned"
#
#     processed_dir.mkdir(parents=True, exist_ok=True)
#     config_dir.mkdir(parents=True, exist_ok=True)
#     return root, raw_dir, processed_dir, config_dir
#
#
# # ============================================================
# # 1. Regime 判斷核心邏輯（支援 peak / trough）
# # ============================================================
#
# def regime_threshold(s: pd.Series, kind: str, mode: str) -> np.ndarray:
#     """
#     將原始數列轉成「處於極端 regime 的區間」(bool array)。
#
#     kind: "peak" 或 "trough"
#     mode: "zero" / "quantile" / "zscore" / "quantile_15y" / "zscore_15y"
#     """
#     arr = s.values.astype(float)
#     n = len(arr)
#
#     # ---- 靜態閾值 ----
#     if mode == "zero":
#         return arr <= 0 if kind == "trough" else arr >= 0
#
#     if mode == "quantile":
#         q = 0.3 if kind == "trough" else 0.7
#         thr = np.nanquantile(arr, q)
#         return arr <= thr if kind == "trough" else arr >= thr
#
#     if mode == "zscore":
#         m, sd = np.nanmean(arr), np.nanstd(arr)
#         thr = (m - sd) if kind == "trough" else (m + sd)
#         return arr <= thr if kind == "trough" else arr >= thr
#
#     # ---- 滾動 15 年 (約 180 個月) 閾值 ----
#     win = 180
#     reg = np.zeros(n, dtype=bool)
#
#     for i in range(n):
#         left = max(0, i - win)
#         seg = arr[left:i + 1]
#         seg = seg[~np.isnan(seg)]
#         if seg.size == 0:
#             continue
#
#         if mode == "quantile_15y":
#             q = 0.3 if kind == "trough" else 0.7
#             thr = np.nanquantile(seg, q)
#             reg[i] = arr[i] <= thr if kind == "trough" else arr[i] >= thr
#
#         elif mode == "zscore_15y":
#             m, sd = np.nanmean(seg), np.nanstd(seg)
#             thr = (m - sd) if kind == "trough" else (m + sd)
#             reg[i] = arr[i] <= thr if kind == "trough" else arr[i] >= thr
#
#     return reg
#
#
# # ---------------- raw_turning 變體 ----------------
#
# def _detect_raw_onset(reg: np.ndarray) -> np.ndarray:
#     """
#     版本 A：onset（完全因果）
#       - 從「非極端」→「進入極端」的那一期，標為 raw turning。
#     """
#     reg_shift = np.roll(reg, 1)
#     reg_shift[0] = False
#     return (~reg_shift) & reg
#
#
# def _detect_raw_past_local(
#     s: pd.Series,
#     reg: np.ndarray,
#     kind: str,
#     p: int,
# ) -> np.ndarray:
#     """
#     版本 B：past_local（完全因果）
#       - 只看「過去 p 期（含當期）」的 window：
#           trough: 若當期是 [t-p+1, t] 中的最低點 → raw turning
#           peak  : 若當期是 [t-p+1, t] 中的最高點 → raw turning
#       - 不看未來 → 避免資訊洩漏。
#     """
#     arr = s.values.astype(float)
#     n = len(arr)
#     raw = np.zeros(n, dtype=bool)
#
#     p = max(1, int(p))
#
#     for i in range(n):
#         if not reg[i]:
#             continue
#
#         left = max(0, i - p + 1)
#         window = arr[left:i + 1]
#         if np.all(np.isnan(window)) or np.isnan(arr[i]):
#             continue
#
#         if kind == "trough":
#             if arr[i] == np.nanmin(window):
#                 raw[i] = True
#         else:
#             if arr[i] == np.nanmax(window):
#                 raw[i] = True
#
#     return raw
#
#
# def _detect_raw_regime_rebound(
#     s: pd.Series,
#     reg: np.ndarray,
#     kind: str,
#     q: int,
# ) -> np.ndarray:
#     """
#     版本 C：regime_rebound（完全因果）
#
#     想像流程：
#       - 進入一段 regime=True 的區間視為一段「候選低谷/高峰期」
#       - 在這段區間內，隨時間往前走：
#           * 用「目前看到的資料」維持區間內的最小值/最大值位置 best_idx
#           * 同時觀察 diff 的連續回升 / 回落次數（q）
#       - 一旦觀察到連續 q 期「往上」（trough）或「往下」（peak）：
#           → 就在「目前為止這段的極值點 best_idx」標記 raw turning
#           → 並且該段 regime 只標一次 raw（避免多次）
#
#     完全不看未來，只用「走到現在為止的歷史」判斷。
#     """
#     arr = s.values.astype(float)
#     n = len(arr)
#     raw = np.zeros(n, dtype=bool)
#
#     q = max(1, int(q))
#
#     # diff[i] = s[i] - s[i-1]
#     diff = np.diff(arr, prepend=np.nan)
#
#     i = 0
#     while i < n:
#         if not reg[i]:
#             i += 1
#             continue
#
#         # 進入一段連續的 regime=True 區間
#         block_start = i
#         best_idx = i
#         best_val = arr[i]
#         consecutive_good = 0
#         fired = False
#
#         j = i + 1
#         while j < n and reg[j]:
#             # 更新 block 內目前為止的極值
#             if not np.isnan(arr[j]):
#                 if np.isnan(best_val):
#                     best_val = arr[j]
#                     best_idx = j
#                 else:
#                     if kind == "trough":
#                         if arr[j] < best_val:
#                             best_val = arr[j]
#                             best_idx = j
#                     else:
#                         if arr[j] > best_val:
#                             best_val = arr[j]
#                             best_idx = j
#
#             # 觀察 diff 是否連續朝正確方向
#             if not np.isnan(diff[j]):
#                 if (kind == "trough" and diff[j] > 0) or (kind == "peak" and diff[j] < 0):
#                     consecutive_good += 1
#                     if (not fired) and consecutive_good >= q and not np.isnan(best_val):
#                         raw[best_idx] = True
#                         fired = True
#                 else:
#                     consecutive_good = 0
#             else:
#                 consecutive_good = 0
#
#             j += 1
#
#         # 下一段
#         i = j
#
#     return raw
#
#
# def detect_regime_raw(
#     s: pd.Series,
#     kind: str,
#     mode: str,
#     raw_method: str,
#     p: int | None = None,
#     q: int | None = None,
# ) -> pd.Series:
#     """
#     根據 raw_method 決定 raw_turning 的定義：
#       - "onset"          : 進入 regime 的第一個點（因果）
#       - "past_local"     : 過去 p 期 local peak / trough（因果）
#       - "regime_rebound" : 在 regime 內，連續 q 期回升/回落後，標該段內極值（因果）
#     """
#     reg = regime_threshold(s, kind, mode)
#
#     if raw_method == "onset":
#         raw_arr = _detect_raw_onset(reg)
#
#     elif raw_method == "past_local":
#         if p is None:
#             p = 6
#         raw_arr = _detect_raw_past_local(s, reg, kind, p)
#
#     elif raw_method == "regime_rebound":
#         if q is None:
#             q = 3
#         raw_arr = _detect_raw_regime_rebound(s, reg, kind, q)
#
#     else:
#         # fallback：預設用 onset
#         raw_arr = _detect_raw_onset(reg)
#
#     return pd.Series(raw_arr.astype(bool), index=s.index)
#
#
# def detect_regime_signal(
#     s: pd.Series,
#     kind: str,
#     mode: str,
#     raw_method: str,
#     p: int | None = None,
#     q: int | None = None,
#     signal_shift: int = 1,
# ) -> tuple[pd.Series, pd.Series]:
#     """
#     高階封裝：
#       - 先依 raw_method 找 raw_turning（完全因果）
#       - 再將 raw_turning 往後 shift signal_shift 期當作 signal
#
#     依你的選擇：
#       - 預設 signal_shift = 1（B 選項）
#     """
#     raw = detect_regime_raw(
#         s=s,
#         kind=kind,
#         mode=mode,
#         raw_method=raw_method,
#         p=p,
#         q=q,
#     )
#     signal = raw.shift(signal_shift, fill_value=False).astype(bool)
#     return raw.astype(bool), signal.astype(bool)
#
#
# # ============================================================
# # 2. 檔案 / 欄位 / kind / raw_method 互動式選擇
# # ============================================================
#
# def choose_raw_files(raw_dir: Path) -> list[Path]:
#     files = sorted(raw_dir.glob("*.parquet"))
#     if not files:
#         raise RuntimeError("raw 資料夾沒有 parquet 檔案")
#
#     print("\n可用檔案：")
#     for i, f in enumerate(files):
#         print(f"[{i}] {f.name}")
#
#     sel = input("選擇檔案（如 0,2,3）：").strip()
#     sel = sel.replace(" ", "").replace("，", ",").replace("、", ",")
#     idx = [int(x) for x in sel.split(",") if x.strip().isdigit()]
#
#     chosen = [files[i] for i in idx if 0 <= i < len(files)]
#     if not chosen:
#         raise ValueError("沒有選擇任何檔案")
#     return chosen
#
#
# def choose_column_and_kind(df: pd.DataFrame, file_name: str) -> dict:
#     print("\n==============================")
#     print(f"設定檔案：{file_name}")
#     print("==============================")
#
#     num_cols = df.select_dtypes(include="number").columns
#     if not len(num_cols):
#         raise ValueError(f"{file_name} 中沒有 numeric 欄位")
#
#     for i, c in enumerate(num_cols):
#         print(f"[{i}] {c}")
#
#     cs = input("欄位（預設 0）：").strip()
#     col = num_cols[int(cs)] if cs.isdigit() else num_cols[0]
#
#     kt = input("[1] peak / [2] trough（預設 trough）： ").strip()
#     kind = "peak" if kt == "1" else "trough"
#
#     return dict(file_name=file_name, column=col, kind=kind)
#
#
# def choose_mode() -> str:
#     print("""
# mode：
#   [1] zero
#   [2] quantile
#   [3] zscore
#   [4] quantile_15y
#   [5] zscore_15y
# """)
#     ms = input("選擇（預設 1）： ").strip()
#     mode = {
#         "1": "zero",
#         "2": "quantile",
#         "3": "zscore",
#         "4": "quantile_15y",
#         "5": "zscore_15y",
#     }.get(ms, "zero")
#     return mode
#
#
# def choose_raw_method() -> str:
#     """
#     選擇 raw_turning 的定義方式：
#       1. onset           : 進入 regime 的第一個點
#       2. past_local      : 過去 p 期 local peak / trough（因果）
#       3. regime_rebound  : regime 內累積 q 期回升 / 回落（因果）
#     """
#     print("""
# raw_method：
#   [1] onset           → 進入 regime 的第一個點
#   [2] past_local      → 過去 p 期 local peak / trough
#   [3] regime_rebound  → regime 內連續 q 期回升/回落後，標該段極值
# """)
#     rs = input("選擇 raw_method（預設 1）： ").strip()
#     raw_method = {
#         "1": "onset",
#         "2": "past_local",
#         "3": "regime_rebound",
#     }.get(rs, "onset")
#
#     return raw_method
#
#
# def choose_param_for_raw_method(raw_method: str) -> dict:
#     """
#     給「手動模式」使用：
#       - 若 raw_method 需要 p 或 q，就問你要用哪個值。
#     """
#     cfg: dict = {"raw_method": raw_method, "p": None, "q": None}
#
#     if raw_method == "past_local":
#         val = input("請輸入 past window p（預設 6，可用 3~10）： ").strip()
#         if val.isdigit():
#             p = int(val)
#         else:
#             p = 6
#         p = max(1, min(p, 120))
#         cfg["p"] = p
#
#     elif raw_method == "regime_rebound":
#         val = input("請輸入 q（連續回升/回落期數，預設 3，建議 1~10）： ").strip()
#         if val.isdigit():
#             q = int(val)
#         else:
#             q = 3
#         q = max(1, min(q, 120))
#         cfg["q"] = q
#
#     return cfg
#
#
# # ============================================================
# # 3. Auto-Tune label generator
# # ============================================================
#
# def build_labels_for_phase(s: pd.Series, kind: str, phase_name: str) -> List[pd.Timestamp]:
#     ranges = PHASE_RANGES.get(phase_name, [])
#     labels: List[pd.Timestamp] = []
#
#     for start, end in ranges:
#         win = s.loc[start:end].dropna()
#         if win.empty:
#             continue
#         t = win.idxmax() if kind == "peak" else win.idxmin()
#         labels.append(pd.to_datetime(t))
#
#     return labels
#
#
# # ============================================================
# # 3-A. Scoring function
# # ============================================================
#
# def score_turning_f1_tolerant(
#     pred: pd.Series,
#     turning_dates: List[pd.Timestamp],
#     index=None,
#     k: int = 2,
#     lag_penalty: float = 0.2
# ) -> float:
#     if index is None:
#         index = pred.index
#
#     idx = pd.to_datetime(index)
#     if len(idx) == 0:
#         return 0.0
#
#     base = idx[0]
#
#     def month_num(ts):
#         ts = pd.Timestamp(ts)
#         return (ts.year - base.year) * 12 + (ts.month - base.month)
#
#     pred = pred.astype(bool)
#     pred_idx = idx[pred]
#
#     if len(pred_idx) == 0 or not turning_dates:
#         return 0.0
#
#     pred_m = [month_num(x) for x in pred_idx]
#     true_m = [month_num(t) for t in turning_dates]
#
#     tp = 0
#     matched = set()
#     lags: List[float] = []
#
#     for pm in pred_m:
#         diffs = [pm - tm for tm in true_m]
#         abs_d = [abs(d) for d in diffs]
#         j = int(np.argmin(abs_d))
#
#         if abs_d[j] <= k and j not in matched:
#             matched.add(j)
#             tp += 1
#             lags.append(max(0, diffs[j]))
#
#     fp = len(pred_m) - tp
#     fn = len(true_m) - tp
#
#     precision = tp / (tp + fp) if tp + fp > 0 else 0
#     recall = tp / (tp + fn) if tp + fn > 0 else 0
#
#     if precision == 0 or recall == 0:
#         return 0.0
#
#     f1 = (2 * precision * recall) / (precision + recall)
#     if lags:
#         f1 = f1 / (1 + lag_penalty * np.mean(lags))
#
#     return float(f1)
#
#
# def event_distance_months(signal: pd.Series, labels: List[pd.Timestamp], index=None) -> float:
#     if index is None:
#         index = signal.index
#
#     idx = pd.to_datetime(index)
#     sig_idx = idx[signal.astype(bool)]
#
#     if len(sig_idx) == 0 or not labels:
#         return 999.0
#
#     base = idx[0]
#
#     def month_num(ts):
#         ts = pd.Timestamp(ts)
#         return (ts.year - base.year) * 12 + (ts.month - base.month)
#
#     sig_m = [month_num(x) for x in sig_idx]
#     lab_m = [month_num(x) for x in labels]
#
#     dist: List[float] = []
#     for lm in lab_m:
#         diffs = [abs(sm - lm) for sm in sig_m]
#         dist.append(min(diffs))
#     return float(np.mean(dist))
#
#
# def evaluate_with_labels(
#     s: pd.Series,
#     signal: pd.Series,
#     labels: List[pd.Timestamp],
#     k: int = 2,
#     lag_penalty: float = 0.2,
# ) -> float:
#     f1 = score_turning_f1_tolerant(
#         pred=signal,
#         turning_dates=labels,
#         index=s.index,
#         k=k,
#         lag_penalty=lag_penalty,
#     )
#     if f1 <= 0:
#         return -1e6
#
#     dist = event_distance_months(signal, labels, index=s.index)
#     density = float(signal.sum()) / len(signal)
#
#     # 權重：F1 為主，距離與訊號密度為懲罰項
#     return float(3 * f1 - 0.3 * dist - 2 * density)
#
#
# # ============================================================
# # 4. Auto-Tune
# # ============================================================
#
# def _choose_phase_for_tune() -> str:
#     print("\n可用 phase：")
#     keys = list(PHASE_RANGES.keys())
#     usable = [i for i, k in enumerate(keys) if PHASE_RANGES[k]]
#
#     for i, k in enumerate(keys):
#         tag = "(有區間)" if PHASE_RANGES[k] else "(不可用)"
#         print(f"[{i}] {k} {tag}")
#
#     if not usable:
#         raise RuntimeError("PHASE_RANGES 沒有任何可用 phase（都沒有區間）。")
#
#     sel = input("選擇 phase（預設第一個有區間的）： ").strip()
#     idx = int(sel) if sel.isdigit() and int(sel) in usable else usable[0]
#     return keys[idx]
#
#
# def _get_unique_config_path(config_dir: Path, base_name: str) -> Path:
#     """
#     若檔案已存在，依序加上 _1, _2, ...，直到找到尚未使用的檔名。
#     base_name 例如： GDPC1.yoy.trough.recovery.best.json
#     """
#     if not base_name.endswith(".json"):
#         base_name = base_name + ".json"
#
#     path = config_dir / base_name
#     if not path.exists():
#         return path
#
#     stem = base_name[:-5]  # 去掉 ".json"
#     suffix = ".json"
#     counter = 1
#     while True:
#         candidate = config_dir / f"{stem}_{counter}{suffix}"
#         if not candidate.exists():
#             return candidate
#         counter += 1
#
#
# def save_best_param(
#     config_dir: Path,
#     file_stem: str,
#     column: str,
#     kind: str,
#     phase: str,
#     best_param: dict,
# ) -> Path:
#     """
#     檔名格式（ base_name ）：
#       <file_stem>.<column>.<kind>.<phase>.best.json
#     若重複則自動加 _1, _2, ...
#     """
#     base_name = f"{file_stem}.{column}.{kind}.{phase}.best.json"
#     out_path = _get_unique_config_path(config_dir, base_name)
#
#     payload = best_param.copy()
#     payload.setdefault("file_stem", file_stem)
#     payload.setdefault("column", column)
#     payload.setdefault("kind", kind)
#     payload.setdefault("phase", phase)
#
#     with open(out_path, "w") as f:
#         json.dump(payload, f, indent=4, default=str)
#
#     return out_path
#
#
# def load_best_param(config_dir: Path, file_stem: str, column: str, kind: str) -> dict:
#     """
#     讀取 Auto-Tune 設定。
#
#     pattern：
#       <file_stem>.<column>.<kind>.*.best*.json
#
#     若有多個，會列出所有候選，讓你手動選擇要用哪一個。
#     """
#     pattern = f"{file_stem}.{column}.{kind}.*.best*.json"
#     files = list(config_dir.glob(pattern))
#     if not files:
#         raise FileNotFoundError("無 Auto-Tune 設定")
#
#     # 讀取全部 json，蒐集資訊
#     configs: List[tuple[Path, dict]] = []
#     for f in files:
#         try:
#             data = json.loads(Path(f).read_text())
#         except Exception:
#             continue
#         configs.append((f, data))
#
#     if not configs:
#         raise FileNotFoundError("找到檔案但沒有任何有效的 Auto-Tune json")
#
#     print("\n可用 Auto-Tune 設定：")
#     for i, (f, data) in enumerate(configs):
#         score_raw = data.get("score", None)
#         try:
#             score = float(score_raw)
#             score_str = f"{score:.4f}"
#         except (TypeError, ValueError):
#             score_str = "NA"
#
#         mode = data.get("mode", "NA")
#         raw_method = data.get("raw_method", "onset")
#         p = data.get("p", None)
#         q = data.get("q", None)
#         phase = data.get("phase", "NA")
#
#         extra = []
#         if p is not None:
#             extra.append(f"p={p}")
#         if q is not None:
#             extra.append(f"q={q}")
#         extra_str = ", ".join(extra) if extra else ""
#
#         print(
#             f"[{i}] {f.name}  "
#             f"(score={score_str}, mode={mode}, raw_method={raw_method}, {extra_str}, phase={phase})"
#         )
#
#     sel = input("選擇要使用的 Auto-Tune 設定（預設 0）： ").strip()
#     try:
#         idx = int(sel)
#         if not (0 <= idx < len(configs)):
#             idx = 0
#     except ValueError:
#         idx = 0
#
#     chosen_file, best_param = configs[idx]
#
#     score_raw = best_param.get("score", None)
#     try:
#         score = float(score_raw)
#         score_str = f"{score:.4f}"
#     except (TypeError, ValueError):
#         score_str = "NA"
#
#     print(
#         "使用 Auto-Tune 設定："
#         f"{chosen_file.name} "
#         f"(score={score_str}, "
#         f"mode={best_param.get('mode')}, "
#         f"raw_method={best_param.get('raw_method', 'onset')}, "
#         f"p={best_param.get('p')}, "
#         f"q={best_param.get('q')}, "
#         f"k={best_param.get('k')}, "
#         f"lag_penalty={best_param.get('lag_penalty')})"
#     )
#
#     return best_param
#
#
# def run_regime_auto_tune():
#     """
#     Auto-Tune 模式（支援多檔案）
#       - 你先選擇 raw_method（onset / past_local / regime_rebound）
#       - 再由程式自動搜尋：
#           * mode
#           * 若 raw_method=past_local → p in {3..10}
#           * 若 raw_method=regime_rebound → q in {1..6}
#           * k, lag_penalty
#       - signal 一律 = raw_turning 往後 1 期
#     """
#     _, raw_dir, _, config_dir = _get_paths()
#
#     print("\n==============================")
#     print("Regime Auto-Tune（監督式, 支援多檔案）")
#     print("==============================\n")
#
#     paths = choose_raw_files(raw_dir)
#
#     for pth in paths:
#         print("\n====================================")
#         print(f"Auto-Tune 目標檔案：{pth.name}")
#         print("====================================")
#
#         df = pd.read_parquet(pth)
#         if "date" not in df.columns:
#             print(f"{pth.name} 缺少 date 欄位，跳過此檔案。")
#             continue
#
#         df["date"] = pd.to_datetime(df["date"])
#         df = df.sort_values("date").set_index("date")
#
#         cfg_basic = choose_column_and_kind(df, pth.name)
#         s = df[cfg_basic["column"]].astype(float)
#         kind = cfg_basic["kind"]
#
#         raw_method = choose_raw_method()
#         phase_name = _choose_phase_for_tune()
#
#         print(
#             f"file={pth.name}, col={cfg_basic['column']}, "
#             f"kind={kind}, raw_method={raw_method}, phase={phase_name}"
#         )
#
#         labels = build_labels_for_phase(s, kind, phase_name)
#         if not labels:
#             print(f"{pth.name} 在 phase={phase_name} 上沒有有效 label，跳過。")
#             continue
#
#         modes = ["zero", "quantile", "zscore", "quantile_15y", "zscore_15y"]
#         k_candidates = [1, 2, 3, 4, 5]
#         lag_penalty_candidates = [0.0, 0.1, 0.2, 0.3, 0.5]
#
#         # 依 raw_method 決定要不要搜尋 p 或 q
#         if raw_method == "past_local":
#             p_candidates = list(range(3, 11))  # 3~10
#             q_candidates = [None]
#         elif raw_method == "regime_rebound":
#             p_candidates = [None]
#             q_candidates = list(range(1, 7))   # 1~6
#         else:
#             p_candidates = [None]
#             q_candidates = [None]
#
#         print("\n開始 Grid Search...")
#
#         best_score = -99999.0
#         best_param: dict | None = None
#
#         for mode in modes:
#             for p_val in p_candidates:
#                 for q_val in q_candidates:
#                     # 固定 raw_method+mode+p/q 後，先算一份 base signal
#                     raw_base, signal_base = detect_regime_signal(
#                         s=s,
#                         kind=kind,
#                         mode=mode,
#                         raw_method=raw_method,
#                         p=p_val,
#                         q=q_val,
#                         signal_shift=1,  # 依你的選擇：signal = raw + 1
#                     )
#
#                     for k in k_candidates:
#                         for lag_penalty in lag_penalty_candidates:
#                             score = evaluate_with_labels(
#                                 s=s,
#                                 signal=signal_base,
#                                 labels=labels,
#                                 k=k,
#                                 lag_penalty=lag_penalty,
#                             )
#
#                             print(
#                                 f"mode={mode:12s}  raw={raw_method:14s}  "
#                                 f"p={str(p_val):>3s}  q={str(q_val):>3s}  "
#                                 f"k={k}  lag={lag_penalty:.1f}  "
#                                 f"→ score={score:.4f}"
#                             )
#
#                             if score > best_score:
#                                 best_score = score
#                                 best_param = dict(
#                                     file_stem=pth.stem,
#                                     column=cfg_basic["column"],
#                                     kind=kind,
#                                     mode=mode,
#                                     raw_method=raw_method,
#                                     p=p_val,
#                                     q=q_val,
#                                     k=k,
#                                     lag_penalty=lag_penalty,
#                                     score=score,
#                                     phase=phase_name,
#                                 )
#
#         if best_param is None:
#             print(f"{pth.name} 無法找到合理的最佳參數，跳過。")
#             continue
#
#         print("\n最佳參數如下：")
#         print(best_param)
#
#         out_path = save_best_param(
#             config_dir=config_dir,
#             file_stem=pth.stem,
#             column=cfg_basic["column"],
#             kind=kind,
#             phase=phase_name,
#             best_param=best_param,
#         )
#
#         print(f"已儲存 Auto-Tune 結果：{out_path}")
#
#     print("\n所有檔案 Auto-Tune 已完成。")
#
#
# # ============================================================
# # 5. 手動模式：讀檔 → 偵測 → 存到 processed/ → 自動畫圖
# # ============================================================
# def run_regime_manual():
#     """
#     手動模式：
#       - 選擇檔案
#       - 選欄位 / kind
#       - 問是否套用 Auto-Tune 設定
#       - 偵測 raw_turning / signal
#       - 輸出 individual CSV
#       - 最後統一繪圖 + composite signal 輸出
#     """
#     _, raw_dir, processed_dir, config_dir = _get_paths()
#
#     print("\n==============================")
#     print("Regime Detection（手動模式）")
#     print("==============================\n")
#
#     paths = choose_raw_files(raw_dir)
#
#     plot_items: List[dict] = []
#
#     for pth in paths:
#         df = pd.read_parquet(pth)
#         if "date" not in df.columns:
#             raise ValueError(f"{pth.name} 缺少 date 欄位")
#
#         df["date"] = pd.to_datetime(df["date"])
#         df = df.sort_values("date").set_index("date")
#
#         # --------------------------------------------
#         # Step 1. 選欄位與 peak/trough
#         # --------------------------------------------
#         cfg = choose_column_and_kind(df, pth.name)
#         s = df[cfg["column"]].astype(float)
#
#         # --------------------------------------------
#         # Step 2. 是否載入 Auto-Tune
#         # --------------------------------------------
#         use_auto = input(
#             "是否載入 Auto-Tune 設定覆蓋 mode/raw_method/p/q？(y/n)： "
#         ).strip().lower()
#
#         if use_auto == "y":
#             try:
#                 best_param = load_best_param(
#                     config_dir=config_dir,
#                     file_stem=pth.stem,
#                     column=cfg["column"],
#                     kind=cfg["kind"],
#                 )
#
#                 cfg["mode"] = best_param.get("mode", "zero")
#                 cfg["raw_method"] = best_param.get("raw_method", "onset")
#                 cfg["p"] = best_param.get("p")
#                 cfg["q"] = best_param.get("q")
#
#                 print(
#                     "已套用 Auto-Tune："
#                     f"mode={cfg['mode']}, "
#                     f"raw_method={cfg['raw_method']}, "
#                     f"p={cfg.get('p')}, "
#                     f"q={cfg.get('q')}"
#                 )
#
#             except FileNotFoundError as e:
#                 print(f"找不到 Auto-Tune 結果：{e}，改為手動設定。")
#                 cfg["mode"] = choose_mode()
#                 pm = choose_param_for_raw_method(choose_raw_method())
#                 cfg["raw_method"] = pm["raw_method"]
#                 cfg["p"] = pm["p"]
#                 cfg["q"] = pm["q"]
#
#         else:
#             cfg["mode"] = choose_mode()
#             pm = choose_param_for_raw_method(choose_raw_method())
#             cfg["raw_method"] = pm["raw_method"]
#             cfg["p"] = pm["p"]
#             cfg["q"] = pm["q"]
#
#         # --------------------------------------------
#         # Step 3. 計算 raw_turning + signal
#         # --------------------------------------------
#         raw_turn, signal = detect_regime_signal(
#             s=s,
#             kind=cfg["kind"],
#             mode=cfg["mode"],
#             raw_method=cfg["raw_method"],
#             p=cfg.get("p"),
#             q=cfg.get("q"),
#             signal_shift=1,  # signal = raw + 1 期（避免資料外洩）
#         )
#
#         result = pd.DataFrame({
#             "date": s.index,
#             "value": s.values,
#             "raw_turning": raw_turn.values,
#             "signal": signal.values,
#         })
#
#         print("\n結果（最後 10 列）：")
#         print(result.tail(10))
#
#         out_path = processed_dir / f"{pth.stem}.{cfg['column']}.signal.csv"
#         result.to_csv(out_path, index=False)
#         print(f"已輸出：{out_path}\n")
#
#         plot_items.append(
#             {
#                 "name": f"{pth.stem}.{cfg['column']} ({cfg['kind']}, raw={cfg['raw_method']})",
#                 "series": s,
#                 "raw_turning": raw_turn,
#                 "signal": signal,
#             }
#         )
#
#     print("\n手動模式全部處理完成。")
#
#     # --------------------------------------------
#     # Step 4. composite signal + 繪圖
#     # --------------------------------------------
#     if not plot_items:
#         print("沒有可繪圖的項目，結束。")
#         return
#
#     th = input("Composite 門檻 threshold（預設 0.5，例如 0.66）： ").strip()
#     try:
#         threshold = float(th) if th else 0.5
#     except ValueError:
#         print("輸入非數字，使用預設 0.5")
#         threshold = 0.5
#
#     print(f"使用 threshold = {threshold}")
#     print("開始繪圖（請先點一下視窗，再用方向鍵移動游標）...")
#
#     # ⭐【關鍵】只呼叫一次，並取得 composite DataFrame
#     df_signals = plot_regime_series_batch(plot_items, threshold=threshold)
#
#     # === 產生 voting debug table ===
#     df_debug = extract_voting_debug_table(df_signals)
#
#     debug_path = processed_dir / f"composite_voting_debug_threshold_{threshold}.csv"
#     df_debug.to_csv(debug_path, index=False)
#     print(f"Composite voting 詳細數據已輸出：{debug_path}")
#
#     # --------------------------------------------
#     # Step 5. 儲存 composite signal 到 CSV
#     # --------------------------------------------
#     fname = f"composite_signals_threshold_{threshold}.csv"
#     out_path = processed_dir / fname
#     df_signals.to_csv(out_path)
#     print(f"Composite signals 已儲存：{out_path}")
#
#
# def extract_voting_debug_table(df_signals: pd.DataFrame) -> pd.DataFrame:
#     """
#     分析 composite voting：
#     - true_count    ：True 的數量
#     - false_count   ：False 的數量
#     - nan_count     ：NaN 的數量
#     - valid_series  ：非 NaN 欄位數（用於 voting denominator）
#     - ratio         ：true_count / valid_series
#     - composite     ：最後的 composite 結果
#
#     輸出為 DataFrame，可再輸出 CSV。
#     """
#     # 找出 composite 欄
#     composite_col = "composite"
#     assert composite_col in df_signals.columns, "df_signals 必須含 composite 欄"
#
#     # 除掉 composite，本體是各 series 的投票
#     series_cols = [c for c in df_signals.columns if c != composite_col]
#
#     debug_rows = []
#
#     for dt, row in df_signals.iterrows():
#         sub = row[series_cols]
#
#         # 計算 true / false / nan
#         true_count = int((sub == True).sum())
#         false_count = int((sub == False).sum())
#         nan_count = int(sub.isna().sum())
#
#         # denominator：有哪些 series 有投票（非 NaN）
#         valid_series = int(sub.notna().sum())
#
#         # 避免除以 0
#         ratio = true_count / valid_series if valid_series > 0 else np.nan
#
#         debug_rows.append({
#             "date": dt,
#             "true_count": true_count,
#             "false_count": false_count,
#             "nan_count": nan_count,
#             "valid_series": valid_series,
#             "ratio": ratio,
#             "composite": row[composite_col],
#         })
#
#     df_debug = pd.DataFrame(debug_rows)
#     df_debug = df_debug.sort_values("date").reset_index(drop=True)
#     return df_debug
#
#
#
# # ============================================================
# # 6. 導覽選單（提供給 main.py 呼叫）
# # ============================================================
#
# def run_regime_menu():
#     """
#     提供一個簡單選單：
#       - [1] 手動模式
#       - [2] Auto-Tune 模式
#     main.py 可以直接呼叫這個函式。
#     """
#     while True:
#         print("""
# ==============================
# Regime Detection Menu
# ==============================
#   [1] 手動偵測（Manual）
#   [2] Auto-Tune（自動尋找最佳參數）
#   [0] 離開
# """)
#         sel = input("選擇： ").strip()
#
#         if sel == "1":
#             run_regime_manual()
#         elif sel == "2":
#             run_regime_auto_tune()
#         elif sel == "0":
#             print("結束 Regime Detection。")
#             break
#         else:
#             print("無效選項，請重新輸入")
#


from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import json

import numpy as np
import pandas as pd

from .plotter import plot_regime_series_batch


# ============================================================
# 0. Phase 標註區間
# ============================================================

PHASE_RANGES: Dict[str, List[Tuple[str, str]]] = {
    "recovery": [
        ("1949-01-01", "1951-01-01"),
        ("1953-06-01", "1956-06-01"),
        ("1957-05-01", "1959-05-01"),
        ("1960-06-01", "1962-06-01"),
        ("1970-01-01", "1973-01-01"),
        ("1973-11-01", "1976-09-01"),
        ("1979-03-01", "1981-01-01"),
        ("1981-01-01", "1984-01-01"),
        ("1988-11-01", "1992-04-01"),
        ("2000-03-01", "2003-04-01"),
        ("2007-08-01", "2010-06-01"),
        ("2017-09-01", "2021-04-01"),
    ],
    "expansion": [("1949-01-01", "1951-01-01"),
        ("1953-06-01", "1956-06-01"),
        ("1957-05-01", "1959-05-01"),
        ("1960-06-01", "1962-06-01"),
        ("1967-12-01", "1976-12-01"),
        ("1972-12-01", "1976-12-01"),
        ("1977-10-01", "1981-09-01"),
        ("1981-09-01", "1985-02-01"),
        ("1988-09-01", "1993-07-01"),
        ("1998-12-01", "2003-11-01"),
        ("2006-08-01", "2011-10-01"),
        ("2018-08-01", "2021-11-01"),],
    "boom": [],
    "recession": [("1949-01-01", "1951-01-01"),
        ("1953-06-01", "1956-06-01"),
        ("1957-05-01", "1959-05-01"),
        ("1960-06-01", "1962-06-01"),
        ("1965-01-01", "1972-01-01"),
        ("1972-11-01", "1977-03-01"),
        ("1978-02-01", "1981-06-01"),
        ("1981-06-01", "1985-09-01"),
        ("1987-09-01", "1992-04-01"),
        ("1997-04-01", "2003-06-01"),
        ("2004-04-01", "2011-10-01"),
        ("2018-06-01", "2021-10-01"),],
}


# ============================================================
# 0-A. 共用路徑工具
# ============================================================

def _get_paths():
    """
    root/
      econdata_test/
      data/
        raw/
        processed/
      config/
        auto_tuned/
        user_presets/
    """
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"

    config_dir = root / "config" / "auto_tuned"
    preset_dir = root / "config" / "user_presets"

    processed_dir.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)
    preset_dir.mkdir(parents=True, exist_ok=True)

    return root, raw_dir, processed_dir, config_dir, preset_dir


# ============================================================
# 1. Regime 判斷核心邏輯（支援 peak / trough）
# ============================================================

def regime_threshold(s: pd.Series, kind: str, mode: str) -> np.ndarray:
    """
    將原始數列轉成「處於極端 regime 的區間」(bool array)。

    kind: "peak" 或 "trough"
    mode: "zero" / "quantile" / "zscore" / "quantile_15y" / "zscore_15y"
    """
    arr = s.values.astype(float)
    n = len(arr)

    # ---- 靜態閾值 ----
    if mode == "zero":
        return arr <= 0 if kind == "trough" else arr >= 0

    if mode == "quantile":
        q = 0.3 if kind == "trough" else 0.7
        thr = np.nanquantile(arr, q)
        return arr <= thr if kind == "trough" else arr >= thr

    if mode == "zscore":
        m, sd = np.nanmean(arr), np.nanstd(arr)
        thr = (m - sd) if kind == "trough" else (m + sd)
        return arr <= thr if kind == "trough" else arr >= thr

    # ---- 滾動 15 年 (約 180 個月) 閾值 ----
    win = 180
    reg = np.zeros(n, dtype=bool)

    for i in range(n):
        left = max(0, i - win)
        seg = arr[left:i + 1]
        seg = seg[~np.isnan(seg)]
        if seg.size == 0:
            continue

        if mode == "quantile_15y":
            q = 0.3 if kind == "trough" else 0.7
            thr = np.nanquantile(seg, q)
            reg[i] = arr[i] <= thr if kind == "trough" else arr[i] >= thr

        elif mode == "zscore_15y":
            m, sd = np.nanmean(seg), np.nanstd(seg)
            thr = (m - sd) if kind == "trough" else (m + sd)
            reg[i] = arr[i] <= thr if kind == "trough" else arr[i] >= thr

    return reg


# ---------------- raw_turning 變體 ----------------

def _detect_raw_onset(reg: np.ndarray) -> np.ndarray:
    """
    版本 A：onset（完全因果）
      - 從「非極端」→「進入極端」的那一期，標為 raw turning。
    """
    reg_shift = np.roll(reg, 1)
    reg_shift[0] = False
    return (~reg_shift) & reg


def _detect_raw_past_local(
    s: pd.Series,
    reg: np.ndarray,
    kind: str,
    p: int,
) -> np.ndarray:
    """
    版本 B：past_local（完全因果）
      - 只看「過去 p 期（含當期）」的 window：
          trough: 若當期是 [t-p+1, t] 中的最低點 → raw turning
          peak  : 若當期是 [t-p+1, t] 中的最高點 → raw turning
      - 不看未來 → 避免資訊洩漏。
    """
    arr = s.values.astype(float)
    n = len(arr)
    raw = np.zeros(n, dtype=bool)

    p = max(1, int(p))

    for i in range(n):
        if not reg[i]:
            continue

        left = max(0, i - p + 1)
        window = arr[left:i + 1]
        if np.all(np.isnan(window)) or np.isnan(arr[i]):
            continue

        if kind == "trough":
            if arr[i] == np.nanmin(window):
                raw[i] = True
        else:
            if arr[i] == np.nanmax(window):
                raw[i] = True

    return raw


def _detect_raw_regime_rebound(
    s: pd.Series,
    reg: np.ndarray,
    kind: str,
    q: int,
) -> np.ndarray:
    """
    版本 C：regime_rebound（完全因果）

    想像流程：
      - 進入一段 regime=True 的區間視為一段「候選低谷/高峰期」
      - 在這段區間內，隨時間往前走：
          * 用「目前看到的資料」維持區間內的最小值/最大值位置 best_idx
          * 同時觀察 diff 的連續回升 / 回落次數（q）
      - 一旦觀察到連續 q 期「往上」（trough）或「往下」（peak）：
          → 就在「目前為止這段的極值點 best_idx」標記 raw turning
          → 並且該段 regime 只標一次 raw（避免多次）

    完全不看未來，只用「走到現在為止的歷史」判斷。
    """
    arr = s.values.astype(float)
    n = len(arr)
    raw = np.zeros(n, dtype=bool)

    q = max(1, int(q))

    # diff[i] = s[i] - s[i-1]
    diff = np.diff(arr, prepend=np.nan)

    i = 0
    while i < n:
        if not reg[i]:
            i += 1
            continue

        # 進入一段連續的 regime=True 區間
        best_idx = i
        best_val = arr[i]
        consecutive_good = 0
        fired = False

        j = i + 1
        while j < n and reg[j]:
            # 更新 block 內目前為止的極值
            if not np.isnan(arr[j]):
                if np.isnan(best_val):
                    best_val = arr[j]
                    best_idx = j
                else:
                    if kind == "trough":
                        if arr[j] < best_val:
                            best_val = arr[j]
                            best_idx = j
                    else:
                        if arr[j] > best_val:
                            best_val = arr[j]
                            best_idx = j

            # 觀察 diff 是否連續朝正確方向
            if not np.isnan(diff[j]):
                if (kind == "trough" and diff[j] > 0) or (kind == "peak" and diff[j] < 0):
                    consecutive_good += 1
                    if (not fired) and consecutive_good >= q and not np.isnan(best_val):
                        raw[best_idx] = True
                        fired = True
                else:
                    consecutive_good = 0
            else:
                consecutive_good = 0

            j += 1

        # 下一段
        i = j

    return raw


def detect_regime_raw(
    s: pd.Series,
    kind: str,
    mode: str,
    raw_method: str,
    p: int | None = None,
    q: int | None = None,
) -> pd.Series:
    """
    根據 raw_method 決定 raw_turning 的定義：
      - "onset"          : 進入 regime 的第一個點（因果）
      - "past_local"     : 過去 p 期 local peak / trough（因果）
      - "regime_rebound" : 在 regime 內，連續 q 期回升/回落後，標該段內極值（因果）
    """
    reg = regime_threshold(s, kind, mode)

    if raw_method == "onset":
        raw_arr = _detect_raw_onset(reg)

    elif raw_method == "past_local":
        if p is None:
            p = 6
        raw_arr = _detect_raw_past_local(s, reg, kind, p)

    elif raw_method == "regime_rebound":
        if q is None:
            q = 3
        raw_arr = _detect_raw_regime_rebound(s, reg, kind, q)

    else:
        # fallback：預設用 onset
        raw_arr = _detect_raw_onset(reg)

    return pd.Series(raw_arr.astype(bool), index=s.index)


def detect_regime_signal(
    s: pd.Series,
    kind: str,
    mode: str,
    raw_method: str,
    p: int | None = None,
    q: int | None = None,
    signal_shift: int = 1,
) -> tuple[pd.Series, pd.Series]:
    """
    高階封裝：
      - 先依 raw_method 找 raw_turning（完全因果）
      - 再將 raw_turning 往後 shift signal_shift 期當作 signal

    依你的選擇：
      - 預設 signal_shift = 1（B 選項）
    """
    raw = detect_regime_raw(
        s=s,
        kind=kind,
        mode=mode,
        raw_method=raw_method,
        p=p,
        q=q,
    )
    signal = raw.shift(signal_shift, fill_value=False).astype(bool)
    return raw.astype(bool), signal.astype(bool)


# ============================================================
# 2. 檔案 / 欄位 / kind / raw_method 互動式選擇
# ============================================================

def choose_raw_files(raw_dir: Path) -> list[Path]:
    files = sorted(raw_dir.glob("*.parquet"))
    if not files:
        raise RuntimeError("raw 資料夾沒有 parquet 檔案")

    print("\n可用檔案：")
    for i, f in enumerate(files):
        print(f"[{i}] {f.name}")

    sel = input("選擇檔案（如 0,2,3）：").strip()
    sel = sel.replace(" ", "").replace("，", ",").replace("、", ",")
    idx = [int(x) for x in sel.split(",") if x.strip().isdigit()]

    chosen = [files[i] for i in idx if 0 <= i < len(files)]
    if not chosen:
        raise ValueError("沒有選擇任何檔案")
    return chosen


def choose_column_and_kind(df: pd.DataFrame, file_name: str) -> dict:
    print("\n==============================")
    print(f"設定檔案：{file_name}")
    print("==============================")

    num_cols = df.select_dtypes(include="number").columns
    if not len(num_cols):
        raise ValueError(f"{file_name} 中沒有 numeric 欄位")

    for i, c in enumerate(num_cols):
        print(f"[{i}] {c}")

    cs = input("欄位（預設 0）：").strip()
    col = num_cols[int(cs)] if cs.isdigit() else num_cols[0]

    kt = input("[1] peak / [2] trough（預設 trough）： ").strip()
    kind = "peak" if kt == "1" else "trough"

    return dict(file_name=file_name, column=col, kind=kind)


def choose_mode() -> str:
    print("""
mode：
  [1] zero
  [2] quantile
  [3] zscore
  [4] quantile_15y
  [5] zscore_15y
""")
    ms = input("選擇（預設 1）： ").strip()
    mode = {
        "1": "zero",
        "2": "quantile",
        "3": "zscore",
        "4": "quantile_15y",
        "5": "zscore_15y",
    }.get(ms, "zero")
    return mode


def choose_raw_method() -> str:
    """
    選擇 raw_turning 的定義方式：
      1. onset           : 進入 regime 的第一個點
      2. past_local      : 過去 p 期 local peak / trough（因果）
      3. regime_rebound  : regime 內累積 q 期回升 / 回落（因果）
    """
    print("""
raw_method：
  [1] onset           → 進入 regime 的第一個點
  [2] past_local      → 過去 p 期 local peak / trough
  [3] regime_rebound  → regime 內連續 q 期回升/回落後，標該段極值
""")
    rs = input("選擇 raw_method（預設 1）： ").strip()
    raw_method = {
        "1": "onset",
        "2": "past_local",
        "3": "regime_rebound",
    }.get(rs, "onset")

    return raw_method


def choose_param_for_raw_method(raw_method: str) -> dict:
    """
    給「手動模式」使用：
      - 若 raw_method 需要 p 或 q，就問你要用哪個值。
    """
    cfg: dict = {"raw_method": raw_method, "p": None, "q": None}

    if raw_method == "past_local":
        val = input("請輸入 past window p（預設 6，可用 3~10）： ").strip()
        if val.isdigit():
            p = int(val)
        else:
            p = 6
        p = max(1, min(p, 120))
        cfg["p"] = p

    elif raw_method == "regime_rebound":
        val = input("請輸入 q（連續回升/回落期數，預設 3，建議 1~10）： ").strip()
        if val.isdigit():
            q = int(val)
        else:
            q = 3
        q = max(1, min(q, 120))
        cfg["q"] = q

    return cfg


# ============================================================
# 3. Auto-Tune label generator
# ============================================================

def build_labels_for_phase(s: pd.Series, kind: str, phase_name: str) -> List[pd.Timestamp]:
    ranges = PHASE_RANGES.get(phase_name, [])
    labels: List[pd.Timestamp] = []

    for start, end in ranges:
        win = s.loc[start:end].dropna()
        if win.empty:
            continue
        t = win.idxmax() if kind == "peak" else win.idxmin()
        labels.append(pd.to_datetime(t))

    return labels


# ============================================================
# 3-A. Scoring function
# ============================================================

def score_turning_f1_tolerant(
    pred: pd.Series,
    turning_dates: List[pd.Timestamp],
    index=None,
    k: int = 2,
    lag_penalty: float = 0.2
) -> float:
    if index is None:
        index = pred.index

    idx = pd.to_datetime(index)
    if len(idx) == 0:
        return 0.0

    base = idx[0]

    def month_num(ts):
        ts = pd.Timestamp(ts)
        return (ts.year - base.year) * 12 + (ts.month - base.month)

    pred = pred.astype(bool)
    pred_idx = idx[pred]

    if len(pred_idx) == 0 or not turning_dates:
        return 0.0

    pred_m = [month_num(x) for x in pred_idx]
    true_m = [month_num(t) for t in turning_dates]

    tp = 0
    matched = set()
    lags: List[float] = []

    for pm in pred_m:
        diffs = [pm - tm for tm in true_m]
        abs_d = [abs(d) for d in diffs]
        j = int(np.argmin(abs_d))

        if abs_d[j] <= k and j not in matched:
            matched.add(j)
            tp += 1
            lags.append(max(0, diffs[j]))

    fp = len(pred_m) - tp
    fn = len(true_m) - tp

    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0

    if precision == 0 or recall == 0:
        return 0.0

    f1 = (2 * precision * recall) / (precision + recall)
    if lags:
        f1 = f1 / (1 + lag_penalty * np.mean(lags))

    return float(f1)


def event_distance_months(signal: pd.Series, labels: List[pd.Timestamp], index=None) -> float:
    if index is None:
        index = signal.index

    idx = pd.to_datetime(index)
    sig_idx = idx[signal.astype(bool)]

    if len(sig_idx) == 0 or not labels:
        return 999.0

    base = idx[0]

    def month_num(ts):
        ts = pd.Timestamp(ts)
        return (ts.year - base.year) * 12 + (ts.month - base.month)

    sig_m = [month_num(x) for x in sig_idx]
    lab_m = [month_num(x) for x in labels]

    dist: List[float] = []
    for lm in lab_m:
        diffs = [abs(sm - lm) for sm in sig_m]
        dist.append(min(diffs))
    return float(np.mean(dist))


def evaluate_with_labels(
    s: pd.Series,
    signal: pd.Series,
    labels: List[pd.Timestamp],
    k: int = 2,
    lag_penalty: float = 0.2,
) -> float:
    f1 = score_turning_f1_tolerant(
        pred=signal,
        turning_dates=labels,
        index=s.index,
        k=k,
        lag_penalty=lag_penalty,
    )
    if f1 <= 0:
        return -1e6

    dist = event_distance_months(signal, labels, index=s.index)
    density = float(signal.sum()) / len(signal)

    # 權重：F1 為主，距離與訊號密度為懲罰項
    return float(3 * f1 - 0.3 * dist - 2 * density)


# ============================================================
# 4. Auto-Tune
# ============================================================

def _choose_phase_for_tune() -> str:
    print("\n可用 phase：")
    keys = list(PHASE_RANGES.keys())
    usable = [i for i, k in enumerate(keys) if PHASE_RANGES[k]]

    for i, k in enumerate(keys):
        tag = "(有區間)" if PHASE_RANGES[k] else "(不可用)"
        print(f"[{i}] {k} {tag}")

    if not usable:
        raise RuntimeError("PHASE_RANGES 沒有任何可用 phase（都沒有區間）。")

    sel = input("選擇 phase（預設第一個有區間的）： ").strip()
    idx = int(sel) if sel.isdigit() and int(sel) in usable else usable[0]
    return keys[idx]


def _get_unique_config_path(config_dir: Path, base_name: str) -> Path:
    """
    若檔案已存在，依序加上 _1, _2, ...，直到找到尚未使用的檔名。
    base_name 例如： GDPC1.yoy.trough.recovery.best.json
    """
    if not base_name.endswith(".json"):
        base_name = base_name + ".json"

    path = config_dir / base_name
    if not path.exists():
        return path

    stem = base_name[:-5]  # 去掉 ".json"
    suffix = ".json"
    counter = 1
    while True:
        candidate = config_dir / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def save_best_param(
    config_dir: Path,
    file_stem: str,
    column: str,
    kind: str,
    phase: str,
    best_param: dict,
) -> Path:
    """
    檔名格式（ base_name ）：
      <file_stem>.<column>.<kind>.<phase>.best.json
    若重複則自動加 _1, _2, ...
    """
    base_name = f"{file_stem}.{column}.{kind}.{phase}.best.json"
    out_path = _get_unique_config_path(config_dir, base_name)

    payload = best_param.copy()
    payload.setdefault("file_stem", file_stem)
    payload.setdefault("column", column)
    payload.setdefault("kind", kind)
    payload.setdefault("phase", phase)

    with open(out_path, "w") as f:
        json.dump(payload, f, indent=4, default=str)

    return out_path


def load_best_param(config_dir: Path, file_stem: str, column: str, kind: str) -> dict:
    """
    讀取 Auto-Tune 設定。

    pattern：
      <file_stem>.<column>.<kind>.*.best*.json

    若有多個，會列出所有候選，讓你手動選擇要用哪一個。
    """
    pattern = f"{file_stem}.{column}.{kind}.*.best*.json"
    files = list(config_dir.glob(pattern))
    if not files:
        raise FileNotFoundError("無 Auto-Tune 設定")

    # 讀取全部 json，蒐集資訊
    configs: List[tuple[Path, dict]] = []
    for f in files:
        try:
            data = json.loads(Path(f).read_text())
        except Exception:
            continue
        configs.append((f, data))

    if not configs:
        raise FileNotFoundError("找到檔案但沒有任何有效的 Auto-Tune json")

    print("\n可用 Auto-Tune 設定：")
    for i, (f, data) in enumerate(configs):
        score_raw = data.get("score", None)
        try:
            score = float(score_raw)
            score_str = f"{score:.4f}"
        except (TypeError, ValueError):
            score_str = "NA"

        mode = data.get("mode", "NA")
        raw_method = data.get("raw_method", "onset")
        p = data.get("p", None)
        q = data.get("q", None)
        phase = data.get("phase", "NA")

        extra = []
        if p is not None:
            extra.append(f"p={p}")
        if q is not None:
            extra.append(f"q={q}")
        extra_str = ", ".join(extra) if extra else ""

        print(
            f"[{i}] {f.name}  "
            f"(score={score_str}, mode={mode}, raw_method={raw_method}, {extra_str}, phase={phase})"
        )

    sel = input("選擇要使用的 Auto-Tune 設定（預設 0）： ").strip()
    try:
        idx = int(sel)
        if not (0 <= idx < len(configs)):
            idx = 0
    except ValueError:
        idx = 0

    chosen_file, best_param = configs[idx]

    score_raw = best_param.get("score", None)
    try:
        score = float(score_raw)
        score_str = f"{score:.4f}"
    except (TypeError, ValueError):
        score_str = "NA"

    print(
        "使用 Auto-Tune 設定："
        f"{chosen_file.name} "
        f"(score={score_str}, "
        f"mode={best_param.get('mode')}, "
        f"raw_method={best_param.get('raw_method', 'onset')}, "
        f"p={best_param.get('p')}, "
        f"q={best_param.get('q')}, "
        f"k={best_param.get('k')}, "
        f"lag_penalty={best_param.get('lag_penalty')})"
    )

    return best_param


def run_regime_auto_tune():
    """
    Auto-Tune 模式（支援多檔案）
      - 你先選擇 raw_method（onset / past_local / regime_rebound）
      - 再由程式自動搜尋：
          * mode
          * 若 raw_method=past_local → p in {3..10}
          * 若 raw_method=regime_rebound → q in {1..6}
          * k, lag_penalty
      - signal 一律 = raw_turning 往後 1 期
    """
    _, raw_dir, _, config_dir, _ = _get_paths()

    print("\n==============================")
    print("Regime Auto-Tune（監督式, 支援多檔案）")
    print("==============================\n")

    paths = choose_raw_files(raw_dir)

    for pth in paths:
        print("\n====================================")
        print(f"Auto-Tune 目標檔案：{pth.name}")
        print("====================================")

        df = pd.read_parquet(pth)
        if "date" not in df.columns:
            print(f"{pth.name} 缺少 date 欄位，跳過此檔案。")
            continue

        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").set_index("date")

        cfg_basic = choose_column_and_kind(df, pth.name)
        s = df[cfg_basic["column"]].astype(float)
        kind = cfg_basic["kind"]

        raw_method = choose_raw_method()
        phase_name = _choose_phase_for_tune()

        print(
            f"file={pth.name}, col={cfg_basic['column']}, "
            f"kind={kind}, raw_method={raw_method}, phase={phase_name}"
        )

        labels = build_labels_for_phase(s, kind, phase_name)
        if not labels:
            print(f"{pth.name} 在 phase={phase_name} 上沒有有效 label，跳過。")
            continue

        modes = ["zero", "quantile", "zscore", "quantile_15y", "zscore_15y"]
        k_candidates = [1, 2, 3, 4, 5]
        lag_penalty_candidates = [0.0, 0.1, 0.2, 0.3, 0.5]

        # 依 raw_method 決定要不要搜尋 p 或 q
        if raw_method == "past_local":
            p_candidates = list(range(3, 11))  # 3~10
            q_candidates = [None]
        elif raw_method == "regime_rebound":
            p_candidates = [None]
            q_candidates = list(range(1, 7))   # 1~6
        else:
            p_candidates = [None]
            q_candidates = [None]

        print("\n開始 Grid Search...")

        best_score = -99999.0
        best_param: dict | None = None

        for mode in modes:
            for p_val in p_candidates:
                for q_val in q_candidates:
                    # 固定 raw_method+mode+p/q 後，先算一份 base signal
                    _, signal_base = detect_regime_signal(
                        s=s,
                        kind=kind,
                        mode=mode,
                        raw_method=raw_method,
                        p=p_val,
                        q=q_val,
                        signal_shift=1,  # 依你的選擇：signal = raw + 1
                    )

                    for k in k_candidates:
                        for lag_penalty in lag_penalty_candidates:
                            score = evaluate_with_labels(
                                s=s,
                                signal=signal_base,
                                labels=labels,
                                k=k,
                                lag_penalty=lag_penalty,
                            )

                            print(
                                f"mode={mode:12s}  raw={raw_method:14s}  "
                                f"p={str(p_val):>3s}  q={str(q_val):>3s}  "
                                f"k={k}  lag={lag_penalty:.1f}  "
                                f"→ score={score:.4f}"
                            )

                            if score > best_score:
                                best_score = score
                                best_param = dict(
                                    file_stem=pth.stem,
                                    column=cfg_basic["column"],
                                    kind=kind,
                                    mode=mode,
                                    raw_method=raw_method,
                                    p=p_val,
                                    q=q_val,
                                    k=k,
                                    lag_penalty=lag_penalty,
                                    score=score,
                                    phase=phase_name,
                                )

        if best_param is None:
            print(f"{pth.name} 無法找到合理的最佳參數，跳過。")
            continue

        print("\n最佳參數如下：")
        print(best_param)

        out_path = save_best_param(
            config_dir=config_dir,
            file_stem=pth.stem,
            column=cfg_basic["column"],
            kind=kind,
            phase=phase_name,
            best_param=best_param,
        )

        print(f"已儲存 Auto-Tune 結果：{out_path}")

    print("\n所有檔案 Auto-Tune 已完成。")


# ============================================================
# 5. 手動模式：讀檔 → 偵測 → 存到 processed/ → 自動畫圖
# ============================================================

def run_regime_manual():
    """
    手動模式：
      - 選擇檔案
      - 選欄位 / kind
      - 問是否套用 Auto-Tune 設定
      - 偵測 raw_turning / signal
      - 輸出 individual CSV
      - 最後統一繪圖 + composite signal 輸出
      - 結束前提供是否儲存為 preset
    """
    _, raw_dir, processed_dir, config_dir, preset_dir = _get_paths()

    print("\n==============================")
    print("Regime Detection（手動模式）")
    print("==============================\n")

    paths = choose_raw_files(raw_dir)

    plot_items: List[dict] = []
    file_configs: List[dict] = []   # ⭐ 用來之後存成 preset

    for pth in paths:
        df = pd.read_parquet(pth)
        if "date" not in df.columns:
            raise ValueError(f"{pth.name} 缺少 date 欄位")

        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").set_index("date")

        # --------------------------------------------
        # Step 1. 選欄位與 peak/trough
        # --------------------------------------------
        cfg = choose_column_and_kind(df, pth.name)
        s = df[cfg["column"]].astype(float)

        # --------------------------------------------
        # Step 2. 是否載入 Auto-Tune
        # --------------------------------------------
        use_auto = input(
            "是否載入 Auto-Tune 設定覆蓋 mode/raw_method/p/q？(y/n)： "
        ).strip().lower()

        if use_auto == "y":
            try:
                best_param = load_best_param(
                    config_dir=config_dir,
                    file_stem=pth.stem,
                    column=cfg["column"],
                    kind=cfg["kind"],
                )

                cfg["mode"] = best_param.get("mode", "zero")
                cfg["raw_method"] = best_param.get("raw_method", "onset")
                cfg["p"] = best_param.get("p")
                cfg["q"] = best_param.get("q")

                print(
                    "已套用 Auto-Tune："
                    f"mode={cfg['mode']}, "
                    f"raw_method={cfg['raw_method']}, "
                    f"p={cfg.get('p')}, "
                    f"q={cfg.get('q')}"
                )

            except FileNotFoundError as e:
                print(f"找不到 Auto-Tune 結果：{e}，改為手動設定。")
                cfg["mode"] = choose_mode()
                pm = choose_param_for_raw_method(choose_raw_method())
                cfg["raw_method"] = pm["raw_method"]
                cfg["p"] = pm["p"]
                cfg["q"] = pm["q"]

        else:
            cfg["mode"] = choose_mode()
            pm = choose_param_for_raw_method(choose_raw_method())
            cfg["raw_method"] = pm["raw_method"]
            cfg["p"] = pm["p"]
            cfg["q"] = pm["q"]

        # --------------------------------------------
        # Step 3. 計算 raw_turning + signal
        # --------------------------------------------
        raw_turn, signal = detect_regime_signal(
            s=s,
            kind=cfg["kind"],
            mode=cfg["mode"],
            raw_method=cfg["raw_method"],
            p=cfg.get("p"),
            q=cfg.get("q"),
            signal_shift=1,  # signal = raw + 1 期（避免資料外洩）
        )

        result = pd.DataFrame({
            "date": s.index,
            "value": s.values,
            "raw_turning": raw_turn.values,
            "signal": signal.values,
        })

        print("\n結果（最後 10 列）：")
        print(result.tail(10))

        out_path = processed_dir / f"{pth.stem}.{cfg['column']}.signal.csv"
        result.to_csv(out_path, index=False)
        print(f"已輸出：{out_path}\n")

        plot_items.append(
            {
                "name": f"{pth.stem}.{cfg['column']} ({cfg['kind']}, raw={cfg['raw_method']})",
                "series": s,
                "raw_turning": raw_turn,
                "signal": signal,
            }
        )

        # ⭐ 記錄這個檔案的設定，之後可以存成 preset
        file_configs.append(
            {
                "file_stem": pth.stem,
                "column": cfg["column"],
                "kind": cfg["kind"],          # "peak" / "trough"
                "mode": cfg["mode"],
                "raw_method": cfg["raw_method"],
                "p": cfg.get("p"),
                "q": cfg.get("q"),
            }
        )

    print("\n手動模式全部處理完成。")

    # --------------------------------------------
    # Step 4. composite signal + 繪圖
    # --------------------------------------------
    if not plot_items:
        print("沒有可繪圖的項目，結束。")
        return

    th = input("Composite 門檻 threshold（預設 0.5，例如 0.66）： ").strip()
    try:
        threshold = float(th) if th else 0.5
    except ValueError:
        print("輸入非數字，使用預設 0.5")
        threshold = 0.5

    print(f"使用 threshold = {threshold}")
    print("開始繪圖（請先點一下視窗，再用方向鍵移動游標）...")

    # ⭐【關鍵】只呼叫一次，並取得 composite DataFrame
    df_signals = plot_regime_series_batch(plot_items, threshold=threshold)

    # === 產生 voting debug table ===
    df_debug = extract_voting_debug_table(df_signals)

    debug_path = processed_dir / f"composite_voting_debug_threshold_{threshold}.csv"
    df_debug.to_csv(debug_path, index=False)
    print(f"Composite voting 詳細數據已輸出：{debug_path}")

    # --------------------------------------------
    # Step 5. 儲存 composite signal 到 CSV
    # --------------------------------------------
    fname = f"composite_signals_threshold_{threshold}.csv"
    out_path = processed_dir / fname
    df_signals.to_csv(out_path)
    print(f"Composite signals 已儲存：{out_path}")

    # --------------------------------------------
    # Step 6. 詢問是否要把本次設定存成 preset
    # --------------------------------------------
    save_preset = input("是否將這次的設定儲存成 preset（y/n）？ ").strip().lower()
    if save_preset == "y":
        preset = {
            "files": file_configs,
            "threshold": float(threshold),
        }

        name = input("請輸入 preset 名稱（不含 .json）： ").strip()
        if not name:
            name = "preset"

        preset_path = preset_dir / f"{name}.preset.json"
        with open(preset_path, "w") as f:
            json.dump(preset, f, indent=4, default=str)

        print(f"Preset 已儲存：{preset_path}")


def extract_voting_debug_table(df_signals: pd.DataFrame) -> pd.DataFrame:
    """
    分析 composite voting：
    - true_count    ：True 的數量
    - false_count   ：False 的數量
    - nan_count     ：NaN 的數量
    - valid_series  ：非 NaN 欄位數（用於 voting denominator）
    - ratio         ：true_count / valid_series
    - composite     ：最後的 composite 結果

    輸出為 DataFrame，可再輸出 CSV。
    """
    # 找出 composite 欄
    composite_col = "composite"
    assert composite_col in df_signals.columns, "df_signals 必須含 composite 欄"

    # 除掉 composite，本體是各 series 的投票
    series_cols = [c for c in df_signals.columns if c != composite_col]

    debug_rows = []

    for dt, row in df_signals.iterrows():
        sub = row[series_cols]

        # 計算 true / false / nan
        true_count = int((sub == True).sum())
        false_count = int((sub == False).sum())
        nan_count = int(sub.isna().sum())

        # denominator：有哪些 series 有投票（非 NaN）
        valid_series = int(sub.notna().sum())

        # 避免除以 0
        ratio = true_count / valid_series if valid_series > 0 else np.nan

        debug_rows.append({
            "date": dt,
            "true_count": true_count,
            "false_count": false_count,
            "nan_count": nan_count,
            "valid_series": valid_series,
            "ratio": ratio,
            "composite": row[composite_col],
        })

    df_debug = pd.DataFrame(debug_rows)
    df_debug = df_debug.sort_values("date").reset_index(drop=True)
    return df_debug


# ============================================================
# 5-B. Preset 讀取與執行
# ============================================================

def load_preset(preset_dir: Path) -> dict:
    """
    讀取 user preset JSON：
      - 從 config/user_presets/ 裡列出 *.preset.json
      - 讓你選一個
      - 回傳其內容（並附上 _preset_file 方便 debug）
    """
    files = sorted(preset_dir.glob("*.preset.json"))
    if not files:
        print("沒有任何 preset 可以使用。")
        return {}

    print("\n可用 preset：")
    for i, f in enumerate(files):
        print(f"[{i}] {f.name}")

    sel = input("選擇 preset（預設 0）： ").strip()
    try:
        idx = int(sel)
        if not (0 <= idx < len(files)):
            idx = 0
    except ValueError:
        idx = 0

    path = files[idx]
    print(f"使用 preset：{path.name}")

    with open(path, "r") as f:
        data = json.load(f)

    data["_preset_file"] = str(path)
    return data


def run_regime_from_preset():
    """
    使用 preset 自動執行 Manual 模式流程（不輸出任何 CSV）：
      - 不再問使用者任何選項
      - 直接依 preset 裡的：
          * file_stem
          * column
          * kind
          * mode
          * raw_method
          * p / q
          * threshold
        來重建各個 signal + composite
      - 不產生任何 CSV（individual / composite / debug 都不輸出）
    """
    _, raw_dir, _, _, preset_dir = _get_paths()

    preset = load_preset(preset_dir)
    if not preset:
        print("沒有選到任何 preset，返回選單。")
        return

    threshold = float(preset.get("threshold", 0.5))
    file_cfgs = preset.get("files", [])

    if not file_cfgs:
        print("preset 中沒有任何 files 設定，無法執行。")
        return

    plot_items: List[dict] = []

    for cfg in file_cfgs:
        file_stem = cfg["file_stem"]
        col = cfg["column"]
        kind = cfg["kind"]
        mode = cfg["mode"]
        raw_method = cfg["raw_method"]
        p_val = cfg.get("p")
        q_val = cfg.get("q")

        pth = raw_dir / f"{file_stem}.parquet"
        if not pth.exists():
            print(f"找不到原始檔案：{pth}，略過。")
            continue

        df = pd.read_parquet(pth)
        if "date" not in df.columns or col not in df.columns:
            print(f"{pth.name} 缺少必要欄位（date 或 {col}），略過。")
            continue

        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").set_index("date")

        s = df[col].astype(float)

        raw_turn, signal = detect_regime_signal(
            s=s,
            kind=kind,
            mode=mode,
            raw_method=raw_method,
            p=p_val,
            q=q_val,
            signal_shift=1,
        )

        plot_items.append(
            {
                "name": f"{file_stem}.{col} ({kind}, raw={raw_method})",
                "series": s,
                "raw_turning": raw_turn,
                "signal": signal,
            }
        )

    if not plot_items:
        print("preset 中沒有任何可繪圖的項目，結束。")
        return

    print(f"\n[preset] 使用 threshold = {threshold}，開始繪圖與 composite 計算...")

    # ⭐ 不輸出 CSV，只畫圖
    df_signals = plot_regime_series_batch(plot_items, threshold=threshold)

    print("\n[preset] 完成：已依 preset 生成所有 signals 與 composite（未輸出任何 CSV）")


# ============================================================
# 6. 導覽選單（提供給 main.py 呼叫）
# ============================================================

def run_regime_menu():
    """
    提供一個簡單選單：
      - [1] 手動模式
      - [2] Auto-Tune 模式
      - [3] 使用 Preset 自動執行 Manual
    main.py 可以直接呼叫這個函式。
    """
    while True:
        print("""
==============================
Regime Detection Menu
==============================
  [1] 手動偵測（Manual）
  [2] Auto-Tune（自動尋找最佳參數）
  [3] 使用 Preset 自動執行 Manual
  [0] 離開
""")
        sel = input("選擇： ").strip()

        if sel == "1":
            run_regime_manual()
        elif sel == "2":
            run_regime_auto_tune()
        elif sel == "3":
            run_regime_from_preset()
        elif sel == "0":
            print("結束 Regime Detection。")
            break
        else:
            print("無效選項，請重新輸入")
