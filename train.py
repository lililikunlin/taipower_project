# -*- coding: utf-8 -*-
"""
台灣每日尖峰電力負載與淨尖峰供電能力預測 — 雙模型訓練與評估腳本
資料來源：政府資料開放平臺 data.gov.tw/dataset/19995（001.csv）
執行方式：python train.py
產出檔案：
  - best_load_model.joblib    最佳尖峰負載預測模型
  - best_supply_model.joblib  最佳淨尖峰供電能力預測模型
  - model_meta.json           雙模型中繼資訊、特徵清單、評估指標與預設情境
  - test_predictions.csv      留出測試集實際值與雙模型預測值（供 app.py 回測使用）
  - outputs/fig1~fig6.png     報告用高解析度圖表
"""

import json
import os
import platform
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")  # 使用非互動式後端，避免伺服器環境跳出視窗錯誤
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)  # 忽略非關鍵的使用者警告訊息

# 檔案路徑常數設定
DATA_PATH = "台灣電力公司過去電力供需資訊dataset19995.csv"
OUTPUT_DIR = "outputs"
LOAD_MODEL_PATH = "best_load_model.joblib"
SUPPLY_MODEL_PATH = "best_supply_model.joblib"
META_PATH = "model_meta.json"
TEST_PRED_PATH = "test_predictions.csv"

# 目標欄位與時間序列切分日
TARGET_LOAD_COL = "尖峰負載(萬瓩)"
TARGET_SUPPLY_COL = "淨尖峰供電能力(萬瓩)"
RESERVE_RATE_COL = "備轉容量率(%)"
SPLIT_DATE = "2026-07-01"  # 此日期之前為訓練集，之後（含）為留出測試集

# 日曆週期特徵欄位（兩模型共用）
CALENDAR_COLS = [
    "month", "dow", "is_weekend", "is_summer",
    "sin_doy", "cos_doy", "sin_dow", "cos_dow",
]
# 負載模型特徵欄位
LOAD_FEATURE_COLS = CALENDAR_COLS + [
    "lag_1", "lag_2", "lag_7", "lag_14",
    "roll_mean_7", "roll_std_7", "diff_1_7",
]
# 供電模型特徵欄位
SUPPLY_FEATURE_COLS = CALENDAR_COLS + [
    "sup_lag_1", "sup_lag_2", "sup_lag_7", "sup_lag_14",
    "sup_roll_mean_7", "sup_roll_std_7", "sup_diff_1_7",
]

# 特徵名稱對照中文標籤（繪製重要度圖表用）
FEATURE_LABELS_ZH = {
    "month": "月份 (month)",
    "dow": "星期幾 (dow)",
    "is_weekend": "是否週末 (is_weekend)",
    "is_summer": "是否夏月 6-9 月 (is_summer)",
    "sin_doy": "年週期 sin_doy",
    "cos_doy": "年週期 cos_doy",
    "sin_dow": "週週期 sin_dow",
    "cos_dow": "週週期 cos_dow",
    "lag_1": "前 1 日負載 (lag_1)",
    "lag_2": "前 2 日負載 (lag_2)",
    "lag_7": "上週同日負載 (lag_7)",
    "lag_14": "兩週前同日負載 (lag_14)",
    "roll_mean_7": "近 7 日平均負載",
    "roll_std_7": "近 7 日負載標準差",
    "diff_1_7": "負載短期變化 (lag_1 - lag_7)",
}


def setup_chinese_font() -> str:
    # 掃描系統已安裝字型，自動挑選可用的繁體中文字型
    available = {f.name for f in fm.fontManager.ttflist}
    for name in [
        "Microsoft JhengHei",
        "PingFang TC",
        "Noto Sans CJK TC",
        "Noto Sans TC",
        "Noto Sans CJK JP",
        "Source Han Sans TW",
        "WenQuanYi Zen Hei",
        "Droid Sans Fallback",
    ]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False  # 正常顯示負號
            return name
    plt.rcParams["axes.unicode_minus"] = False
    return "DejaVu Sans"


def load_and_clean_data(csv_path: str) -> pd.DataFrame:
    # 讀取原始 CSV 並去除欄位前後空白
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    # 將日期欄位轉成 datetime，依時間排序並移除重複日期
    df["dt"] = pd.to_datetime(df["日期"].astype(str), format="%Y%m%d")
    df = df.sort_values("dt").drop_duplicates(subset=["dt"]).reset_index(drop=True)
    # 只保留目標欄位與備轉容量率，剔除目標值缺漏的資料
    clean = df[["dt", TARGET_LOAD_COL, TARGET_SUPPLY_COL, RESERVE_RATE_COL]].copy()
    return clean.dropna(subset=[TARGET_LOAD_COL, TARGET_SUPPLY_COL]).reset_index(drop=True)


def build_features(clean_df: pd.DataFrame) -> pd.DataFrame:
    # 建立基礎特徵表與目標欄位
    feat = pd.DataFrame({
        "dt": clean_df["dt"],
        "y_load": clean_df[TARGET_LOAD_COL],
        "y_supply": clean_df[TARGET_SUPPLY_COL],
        "reserve_rate_actual": clean_df[RESERVE_RATE_COL],
    })
    # 日曆基礎特徵
    feat["month"] = feat["dt"].dt.month
    feat["dow"] = feat["dt"].dt.dayofweek
    feat["is_weekend"] = (feat["dow"] >= 5).astype(int)
    feat["is_summer"] = feat["month"].isin([6, 7, 8, 9]).astype(int)

    # 週期性三角函數編碼，保留首尾相鄰特性
    doy = feat["dt"].dt.dayofyear
    feat["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    feat["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
    feat["sin_dow"] = np.sin(2 * np.pi * feat["dow"] / 7.0)
    feat["cos_dow"] = np.cos(2 * np.pi * feat["dow"] / 7.0)

    # 負載滯後特徵（shift(1) 避免資料洩漏）
    for lag in [1, 2, 7, 14]:
        feat[f"lag_{lag}"] = feat["y_load"].shift(lag)
    feat["roll_mean_7"] = feat["y_load"].shift(1).rolling(7).mean()
    feat["roll_std_7"] = feat["y_load"].shift(1).rolling(7).std()
    feat["diff_1_7"] = feat["lag_1"] - feat["lag_7"]

    # 供電能力滯後特徵（shift(1) 避免資料洩漏）
    for lag in [1, 2, 7, 14]:
        feat[f"sup_lag_{lag}"] = feat["y_supply"].shift(lag)
    feat["sup_roll_mean_7"] = feat["y_supply"].shift(1).rolling(7).mean()
    feat["sup_roll_std_7"] = feat["y_supply"].shift(1).rolling(7).std()
    feat["sup_diff_1_7"] = feat["sup_lag_1"] - feat["sup_lag_7"]

    # 移除建立 lag_14 後產生的前 14 筆缺漏值
    return feat.dropna().reset_index(drop=True)


def calc_metrics(y_true, y_pred) -> dict:
    # 計算迴歸評估指標：MAE、RMSE、MAPE(%) 與 R²
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "MAPE": round(float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def train_and_select(train_df, test_df, feature_cols, target_col, naive_col, label):
    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]
    # 使用 5 折時間序列交叉驗證（不打亂順序，避免未來資料洩漏）
    tscv = TimeSeriesSplit(n_splits=5)

    # 先透過交叉驗證找出 Ridge 回歸最佳正規化係數 alpha
    best_alpha, best_cv = 10.0, float("inf")
    for alpha in [0.1, 1.0, 3.0, 10.0, 30.0, 50.0, 100.0]:
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        cv_mae = -cross_val_score(pipe, X_train, y_train, cv=tscv, scoring="neg_mean_absolute_error").mean()
        if cv_mae < best_cv:
            best_cv = cv_mae
            best_alpha = alpha

    # 定義基準線 (Naive) 與 4 個候選機器學習模型
    candidates = {
        f"Naive ({naive_col})": None,
        f"Ridge (alpha={best_alpha})": make_pipeline(StandardScaler(), Ridge(alpha=best_alpha)),
        "RandomForest": RandomForestRegressor(n_estimators=300, max_depth=10, min_samples_leaf=3, random_state=42),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=4, random_state=42),
    }

    rows, fitted, preds = [], {}, {}
    for name, model in candidates.items():
        if model is None:
            # Naive 基準：直接拿 lag_7（或 sup_lag_7）當作預測值
            cv_scores = [
                mean_absolute_error(y_train.iloc[va], X_train.iloc[va][naive_col])
                for _, va in tscv.split(X_train)
            ]
            cv_mae = float(np.mean(cv_scores))
            pred = test_df[naive_col].values
        else:
            # 計算交叉驗證 MAE，再以完整訓練集擬合模型並預測測試集
            cv_mae = float(-cross_val_score(model, X_train, y_train, cv=tscv, scoring="neg_mean_absolute_error").mean())
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            fitted[name] = model
        m = calc_metrics(y_test, pred)
        preds[name] = pred
        rows.append({
            "Model": name,
            "CV_MAE": round(cv_mae, 2),
            "Test_MAE": m["MAE"],
            "Test_RMSE": m["RMSE"],
            "Test_MAPE": m["MAPE"],
            "Test_R2": m["R2"],
        })

    # 排除 Naive 後，依據最低 CV_MAE 選出最佳模型
    metrics_df = pd.DataFrame(rows)
    ml_rows = metrics_df[~metrics_df["Model"].str.startswith("Naive")]
    best_row = ml_rows.sort_values("CV_MAE").iloc[0]
    best_name = str(best_row["Model"])
    print(f"\n=== 【{label}】模型評估總表（單位：萬瓩）===")
    print(metrics_df.to_string(index=False))
    print(f"[選模] {label} 最佳模型: {best_name} | Test MAE={best_row['Test_MAE']:.2f}, R²={best_row['Test_R2']:.4f}")

    # 計算最佳模型的排列特徵重要度（Permutation Importance）
    perm = permutation_importance(fitted[best_name], X_test, y_test, n_repeats=30, random_state=42, scoring="neg_mean_absolute_error")
    perm_imp = pd.Series(perm.importances_mean, index=feature_cols).sort_values(ascending=False)
    return best_name, fitted[best_name], best_row, rows, preds[best_name], perm_imp, metrics_df


def make_scenario_presets(feat_df: pd.DataFrame) -> dict:
    # 將單筆資料列轉成網頁介面預設情境字典
    def row_to_preset(row: pd.Series, note: str) -> dict:
        return {
            "date": row["dt"].strftime("%Y-%m-%d"),
            "lag_1": round(float(row["lag_1"]), 1),
            "lag_2": round(float(row["lag_2"]), 1),
            "lag_7": round(float(row["lag_7"]), 1),
            "lag_14": round(float(row["lag_14"]), 1),
            "roll_mean_7": round(float(row["roll_mean_7"]), 1),
            "roll_std_7": round(float(row["roll_std_7"]), 1),
            "sup_lag_1": round(float(row["sup_lag_1"]), 1),
            "sup_lag_2": round(float(row["sup_lag_2"]), 1),
            "sup_lag_7": round(float(row["sup_lag_7"]), 1),
            "sup_lag_14": round(float(row["sup_lag_14"]), 1),
            "sup_roll_mean_7": round(float(row["sup_roll_mean_7"]), 1),
            "sup_roll_std_7": round(float(row["sup_roll_std_7"]), 1),
            "note": note,
        }

    # 挑選夏季高溫平日（夏月平日負載最高日）
    summer_wd = feat_df[(feat_df["is_summer"] == 1) & (feat_df["is_weekend"] == 0)]
    r_summer = summer_wd.loc[summer_wd["y_load"].idxmax()]

    # 挑選冬季一般平日（最接近中位數的代表日）
    winter_wd = feat_df[(feat_df["month"].isin([12, 1, 2])) & (feat_df["is_weekend"] == 0) & (feat_df["y_load"] >= 2900)]
    r_winter = winter_wd.loc[(winter_wd["y_load"] - winter_wd["y_load"].median()).abs().idxmin()]

    # 挑選夏季一般週末（7-8 月週末最接近中位數的代表日）
    wknd = feat_df[(feat_df["month"].isin([7, 8])) & (feat_df["is_weekend"] == 1)]
    r_wknd = wknd.loc[(wknd["y_load"] - wknd["y_load"].median()).abs().idxmin()]

    # 以資料最後 14 日建立隔日預估情境（2026-11-30）
    last_row = feat_df.iloc[-1]
    latest_date = last_row["dt"] + pd.Timedelta(days=1)
    y_tail = feat_df["y_load"].values
    s_tail = feat_df["y_supply"].values
    latest_preset = {
        "date": latest_date.strftime("%Y-%m-%d"),
        "lag_1": round(float(y_tail[-1]), 1),
        "lag_2": round(float(y_tail[-2]), 1),
        "lag_7": round(float(y_tail[-7]), 1),
        "lag_14": round(float(y_tail[-14]), 1),
        "roll_mean_7": round(float(np.mean(y_tail[-7:])), 1),
        "roll_std_7": round(float(np.std(y_tail[-7:], ddof=1)), 1),
        "sup_lag_1": round(float(s_tail[-1]), 1),
        "sup_lag_2": round(float(s_tail[-2]), 1),
        "sup_lag_7": round(float(s_tail[-7]), 1),
        "sup_lag_14": round(float(s_tail[-14]), 1),
        "sup_roll_mean_7": round(float(np.mean(s_tail[-7:])), 1),
        "sup_roll_std_7": round(float(np.std(s_tail[-7:], ddof=1)), 1),
        "note": f"依 CSV 最後 14 日自動計算，預測 {latest_date.strftime('%Y-%m-%d')}（原始檔缺該日）",
    }

    return {
        "夏季高溫平日": row_to_preset(r_summer, f"參考歷史日 {r_summer['dt'].strftime('%Y-%m-%d')}（實際負載 {r_summer['y_load']:.1f}／供電 {r_summer['y_supply']:.1f} 萬瓩）"),
        "冬季一般平日": row_to_preset(r_winter, f"參考歷史日 {r_winter['dt'].strftime('%Y-%m-%d')}（實際負載 {r_winter['y_load']:.1f}／供電 {r_winter['y_supply']:.1f} 萬瓩）"),
        "夏季一般週末": row_to_preset(r_wknd, f"參考歷史日 {r_wknd['dt'].strftime('%Y-%m-%d')}（實際負載 {r_wknd['y_load']:.1f}／供電 {r_wknd['y_supply']:.1f} 萬瓩）"),
        "資料隔日預估 (2026-11-30)": latest_preset,
    }


def plot_reports(clean_df, load_mdf, sup_mdf, test_df, load_name, load_pred, sup_name, sup_pred, load_imp):
    # 建立輸出資料夾並統一圖表解析度
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.rcParams["figure.dpi"] = 180

    # Fig 1: 月均趨勢
    tmp = clean_df.copy()
    tmp["ym"] = tmp["dt"].dt.to_period("M").astype(str)
    monthly = tmp.groupby("ym")[[TARGET_SUPPLY_COL, TARGET_LOAD_COL]].mean()
    fig, ax = plt.subplots(figsize=(9, 4.3))
    x = np.arange(len(monthly))
    ax.plot(x, monthly[TARGET_SUPPLY_COL], marker="s", markersize=4, linewidth=2, color="#0284C7", label="淨尖峰供電能力 (月均)")
    ax.plot(x, monthly[TARGET_LOAD_COL], marker="o", markersize=4.5, linewidth=2.2, color="#D1495B", label="尖峰負載 (月均)")
    ax.fill_between(x, monthly[TARGET_LOAD_COL], monthly[TARGET_SUPPLY_COL], color="#0284C7", alpha=0.12, label="平均備轉餘裕")
    ax.set_xticks(x[::2])
    ax.set_xticklabels(monthly.index[::2], rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("萬瓩 (10 MW)")
    ax.set_title("圖 1. 台灣每日淨尖峰供電能力與尖峰負載月均趨勢 (2025-01 ~ 2026-11)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fig1_monthly_trend.png"))
    plt.close(fig)

    # Fig 2: 負載模型比較
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.1))
    names = load_mdf["Model"].tolist()
    colors = ["#8D99AE" if n.startswith("Naive") else ("#D1495B" if n == load_name else "#457B9D") for n in names]
    short_names = [n.replace(" (", "\n(").replace("HistGradientBoosting", "HistGB").replace("GradientBoosting", "GB") for n in names]
    axes[0].bar(short_names, load_mdf["Test_MAE"], color=colors, width=0.58)
    for i, v in enumerate(load_mdf["Test_MAE"]):
        axes[0].text(i, v + 3, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_ylabel("MAE (萬瓩，越低越好)")
    axes[0].set_title("尖峰負載 — 測試集 MAE")
    axes[0].set_ylim(0, load_mdf["Test_MAE"].max() * 1.18)
    axes[0].tick_params(axis="x", labelsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].bar(short_names, load_mdf["Test_R2"], color=colors, width=0.58)
    for i, v in enumerate(load_mdf["Test_R2"]):
        axes[1].text(i, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1].set_ylabel("R² (越高越好)")
    axes[1].set_title("尖峰負載 — 測試集 R²")
    axes[1].set_ylim(0, 1.02)
    axes[1].tick_params(axis="x", labelsize=8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    fig.suptitle("圖 2. 尖峰負載預測模型表現比較", y=1.01, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fig2_load_model_comparison.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 3: 測試集雙線對照
    fig, ax = plt.subplots(figsize=(9.6, 4.5))
    ax.plot(test_df["dt"], test_df["y_supply"], color="#0284C7", linewidth=1.7, label="實際供電能力")
    ax.plot(test_df["dt"], sup_pred, color="#38BDF8", linewidth=1.5, linestyle="--", label=f"預測供電 ({sup_name})")
    ax.plot(test_df["dt"], test_df["y_load"], color="#1D3557", linewidth=1.8, label="實際尖峰負載")
    ax.plot(test_df["dt"], load_pred, color="#E76F51", linewidth=1.6, linestyle="--", label=f"預測負載 ({load_name})")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("萬瓩 (10 MW)")
    ax.set_title("圖 3. 留出測試集雙模型預測與實際值對照 (2026-07-01 ~ 2026-11-29)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True, ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fig3_test_actual_vs_pred.png"))
    plt.close(fig)

    # Fig 4: 負載殘差診斷
    residuals = test_df["y_load"].values - load_pred
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
    axes[0].scatter(load_pred, residuals, alpha=0.65, color="#2A9D8F", edgecolors="white", linewidth=0.5, s=36)
    axes[0].axhline(0, color="#D1495B", linestyle="--", linewidth=1.4)
    axes[0].set_xlabel("預測尖峰負載 (萬瓩)")
    axes[0].set_ylabel("殘差：實際 − 預測 (萬瓩)")
    axes[0].set_title("負載預測值 vs. 殘差散佈")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[1].hist(residuals, bins=22, color="#457B9D", edgecolor="white", alpha=0.88)
    axes[1].axvline(0, color="#D1495B", linestyle="--", linewidth=1.4)
    axes[1].axvline(np.mean(residuals), color="#E9C46A", linestyle="-", linewidth=1.8, label=f"平均誤差: {np.mean(residuals):+.1f}")
    axes[1].set_xlabel("殘差 (萬瓩)")
    axes[1].set_ylabel("天數")
    axes[1].set_title("測試集負載殘差分布直方圖")
    axes[1].legend(frameon=True, fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    fig.suptitle(f"圖 4. 尖峰負載最佳模型 ({load_name}) 殘差診斷", y=1.01, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fig4_residual_analysis.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 5: 負載特徵重要度
    top_imp = load_imp.head(10).iloc[::-1]
    labels_zh = [FEATURE_LABELS_ZH.get(c, c) for c in top_imp.index]
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    bar_colors = ["#E76F51" if v > 15 else "#457B9D" for v in top_imp.values]
    ax.barh(labels_zh, top_imp.values, color=bar_colors)
    for i, v in enumerate(top_imp.values):
        ax.text(max(v, 0) + 1.0, i, f"{v:.1f}", va="center", fontsize=8.5)
    ax.set_xlim(0, max(float(top_imp.max()), 1.0) * 1.15)
    ax.set_xlabel("打亂該特徵後之 MAE 增加量 (萬瓩)")
    ax.set_title(f"圖 5. 尖峰負載模型前 10 大特徵重要度 ({load_name})")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fig5_feature_importance.png"))
    plt.close(fig)

    # Fig 6: 供電能力模型比較
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.1))
    snames = sup_mdf["Model"].tolist()
    scolors = ["#8D99AE" if n.startswith("Naive") else ("#0284C7" if n == sup_name else "#64748B") for n in snames]
    sshort = [n.replace(" (", "\n(").replace("HistGradientBoosting", "HistGB").replace("GradientBoosting", "GB") for n in snames]
    axes[0].bar(sshort, sup_mdf["Test_MAE"], color=scolors, width=0.58)
    for i, v in enumerate(sup_mdf["Test_MAE"]):
        axes[0].text(i, v + 4, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_ylabel("MAE (萬瓩，越低越好)")
    axes[0].set_title("淨尖峰供電能力 — 測試集 MAE")
    axes[0].set_ylim(0, sup_mdf["Test_MAE"].max() * 1.18)
    axes[0].tick_params(axis="x", labelsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].bar(sshort, sup_mdf["Test_R2"], color=scolors, width=0.58)
    for i, v in enumerate(sup_mdf["Test_R2"]):
        axes[1].text(i, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1].set_ylabel("R² (越高越好)")
    axes[1].set_title("淨尖峰供電能力 — 測試集 R²")
    axes[1].set_ylim(0, 1.02)
    axes[1].tick_params(axis="x", labelsize=8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    fig.suptitle("圖 6. 淨尖峰供電能力預測模型表現比較", y=1.01, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fig6_supply_model_comparison.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    # 初始化圖表中文字型
    font_name = setup_chinese_font()
    print(f"[設定] 作業系統: {platform.system()} | 圖表中文字型: {font_name}")

    # 讀取、清理資料、建立特徵，並依日期切分訓練集與測試集
    clean_df = load_and_clean_data(DATA_PATH)
    feat_df = build_features(clean_df)
    train_df = feat_df[feat_df["dt"] < SPLIT_DATE].copy()
    test_df = feat_df[feat_df["dt"] >= SPLIT_DATE].copy()
    print(f"[資料] 原始 {len(clean_df)} 筆 | 可用 {len(feat_df)} 筆 | 訓練 {len(train_df)} 筆 | 測試 {len(test_df)} 筆")

    # 分別訓練與挑選「尖峰負載」與「淨尖峰供電能力」最佳模型
    load_name, load_model, load_best, load_rows, load_pred, load_imp, load_mdf = train_and_select(
        train_df, test_df, LOAD_FEATURE_COLS, "y_load", "lag_7", "尖峰負載"
    )
    sup_name, sup_model, sup_best, sup_rows, sup_pred, sup_imp, sup_mdf = train_and_select(
        train_df, test_df, SUPPLY_FEATURE_COLS, "y_supply", "sup_lag_7", "淨尖峰供電能力"
    )

    # 儲存最佳模型檔
    joblib.dump(load_model, LOAD_MODEL_PATH)
    joblib.dump(sup_model, SUPPLY_MODEL_PATH)

    # 匯出留出測試集的實際值、預測值與誤差供網頁回測使用
    err_df = test_df[["dt", "y_load", "y_supply", "reserve_rate_actual"]].copy()
    err_df["date"] = err_df["dt"].dt.strftime("%Y-%m-%d")
    err_df["pred_load"] = np.round(load_pred, 1)
    err_df["pred_supply"] = np.round(sup_pred, 1)
    err_df["error_load"] = np.round(err_df["y_load"] - err_df["pred_load"], 1)
    err_df["error_supply"] = np.round(err_df["y_supply"] - err_df["pred_supply"], 1)
    err_df["abs_error_load"] = np.abs(err_df["error_load"])
    err_df.drop(columns=["dt"]).to_csv(TEST_PRED_PATH, index=False, encoding="utf-8-sig")

    # 整理並匯出模型中繼資訊與預設情境（model_meta.json）
    presets = make_scenario_presets(feat_df)
    meta = {
        "project_title": "台灣每日尖峰電力負載與供電能力雙模型預測系統",
        "data_source": "https://data.gov.tw/dataset/19995",
        "data_range": f"{clean_df['dt'].min().strftime('%Y-%m-%d')} ~ {clean_df['dt'].max().strftime('%Y-%m-%d')}",
        "total_rows_raw": int(len(clean_df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "split_date": SPLIT_DATE,
        "load_model_name": load_name,
        "load_metrics": {
            "CV_MAE": float(load_best["CV_MAE"]),
            "MAE": float(load_best["Test_MAE"]),
            "RMSE": float(load_best["Test_RMSE"]),
            "MAPE": float(load_best["Test_MAPE"]),
            "R2": float(load_best["Test_R2"]),
        },
        "load_all_models": load_rows,
        "load_feature_cols": LOAD_FEATURE_COLS,
        "supply_model_name": sup_name,
        "supply_metrics": {
            "CV_MAE": float(sup_best["CV_MAE"]),
            "MAE": float(sup_best["Test_MAE"]),
            "RMSE": float(sup_best["Test_RMSE"]),
            "MAPE": float(sup_best["Test_MAPE"]),
            "R2": float(sup_best["Test_R2"]),
        },
        "supply_all_models": sup_rows,
        "supply_feature_cols": SUPPLY_FEATURE_COLS,
        "presets": presets,
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 產出 6 張專題報告圖表
    plot_reports(clean_df, load_mdf, sup_mdf, test_df, load_name, load_pred, sup_name, sup_pred, load_imp)
    print(f"\n[完成] 已匯出: {LOAD_MODEL_PATH}, {SUPPLY_MODEL_PATH}, {META_PATH}, {TEST_PRED_PATH}, 以及 outputs/fig1~fig6.png")


if __name__ == "__main__":
    main()