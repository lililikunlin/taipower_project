# -*- coding: utf-8 -*-
"""
台灣每日尖峰電力負載與供電能力雙模型預測系統 — Gradio 網頁程式
執行方式：python app.py
"""

import json
import os
from datetime import datetime

import gradio as gr
import joblib
import matplotlib
matplotlib.use("Agg")  # 使用非互動式後端，避免伺服器環境繪圖報錯
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd

# 專案相關檔案路徑
LOAD_MODEL_PATH = "best_load_model.joblib"
SUPPLY_MODEL_PATH = "best_supply_model.joblib"
META_PATH = "model_meta.json"
TEST_PRED_PATH = "test_predictions.csv"
RAW_CSV_PATH = "台灣電力公司過去電力供需資訊dataset19995.csv"


def setup_chinese_font():
    # 取得目前程式所在目錄
    base_dir = os.path.dirname(os.path.abspath(__file__))
    # 優先讀取專案資料夾內附的字型檔（Render Linux 環境用）
    for fname in ["font.ttf", "font.ttc", "NotoSansTC-Regular.ttf", "msjh.ttc"]:
        fpath = os.path.join(base_dir, fname)
        if os.path.exists(fpath):
            fm.fontManager.addfont(fpath)
            prop = fm.FontProperties(fname=fpath)
            plt.rcParams["font.sans-serif"] = [prop.get_name(), "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False  # 正常顯示負號
            return

    # 備用：本機系統字型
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
            plt.rcParams["axes.unicode_minus"] = False
            return
    plt.rcParams["axes.unicode_minus"] = False


# 初始化 Matplotlib 中文字型
setup_chinese_font()

# 檢查必要檔案是否存在
for p in [LOAD_MODEL_PATH, SUPPLY_MODEL_PATH, META_PATH, TEST_PRED_PATH]:
    if not os.path.exists(p):
        raise FileNotFoundError(f"找不到 {p}，請先執行：python train.py")

# 載入雙模型、中繼資訊與測試集回測結果
LOAD_MODEL = joblib.load(LOAD_MODEL_PATH)
SUPPLY_MODEL = joblib.load(SUPPLY_MODEL_PATH)
with open(META_PATH, "r", encoding="utf-8") as f:
    META = json.load(f)
TEST_DF = pd.read_csv(TEST_PRED_PATH, encoding="utf-8-sig")
TEST_DF["dt"] = pd.to_datetime(TEST_DF["date"])

# 讀取原始 CSV，供選擇日期時自動帶入歷史 lag 特徵
RAW_DF = pd.read_csv(RAW_CSV_PATH, encoding="utf-8-sig")
RAW_DF["dt"] = pd.to_datetime(RAW_DF["日期"].astype(str), format="%Y%m%d")
RAW_DF = RAW_DF.sort_values("dt").set_index("dt")
LOAD_SERIES = RAW_DF["尖峰負載(萬瓩)"].astype(float)
SUP_SERIES = RAW_DF["淨尖峰供電能力(萬瓩)"].astype(float)

# 取出模型欄位、誤差指標與預設情境常數
LOAD_COLS = META["load_feature_cols"]
SUP_COLS = META["supply_feature_cols"]
LOAD_MAE = float(META["load_metrics"]["MAE"])
SUP_MAE = float(META["supply_metrics"]["MAE"])
LOAD_NAME = META["load_model_name"]
SUP_NAME = META["supply_model_name"]
PRESETS = META["presets"]
WEEKDAY_ZH = ["一", "二", "三", "四", "五", "六", "日"]

# 強制切換至亮色主題，避免系統深色模式導致白字配白底
FORCE_LIGHT_JS = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.href = url.href;
  }
}
"""

# 自訂淺色頁面樣式與隱藏同步用文字框
CUSTOM_CSS = """
body, .gradio-container {
  background-color: #F8FAFC !important;
  color: #0F172A !important;
}
.result-card, .result-card * {
  box-sizing: border-box;
  font-family: "Microsoft JhengHei", "Noto Sans TC", sans-serif;
}
#in_date_hidden {
    display: none !important;
}
"""


def classify_reserve_risk(reserve_cap: float, reserve_rate: float) -> tuple:
    # 依備轉容量與備轉容量率判定供電燈號及對應配色
    if reserve_cap <= 90.0:
        return ("紅燈：限電警戒", "#FEE2E2", "#991B1B", "備轉容量 ≤ 90 萬瓩（常見門檻參考值）")
    if reserve_rate <= 6.0:
        return ("橘燈：供電警戒", "#FFEDD5", "#9A3412", "備轉容量率 ≤ 6%（常見門檻參考值）")
    if reserve_rate < 10.0:
        return ("黃燈：供電吃緊", "#FEF9C3", "#854D0E", "6% < 備轉容量率 < 10%（常見門檻參考值）")
    return ("綠燈：供電充裕", "#DCFCE7", "#166534", "備轉容量率 ≥ 10%（常見門檻參考值）")


def build_feature_rows(
    date_str, lag_1, lag_2, lag_7, lag_14, rm7, rs7,
    sup_lag_1, sup_lag_2, sup_lag_7, sup_lag_14, sup_rm7, sup_rs7,
):
    # 驗證預測日期格式與允許範圍
    if not date_str:
        raise ValueError("請先選擇預測目標日期。")
    dt = datetime.strptime(str(date_str).strip()[:10], "%Y-%m-%d")
    if not (datetime(2025, 1, 15) <= dt <= datetime(2026, 11, 30)):
        raise ValueError("預測目標日期必須介於 2025-01-15 ~ 2026-11-30。")
    # 計算日曆與三角函數週期特徵
    month = dt.month
    dow = dt.weekday()
    doy = dt.timetuple().tm_yday
    cal = {
        "month": month,
        "dow": dow,
        "is_weekend": 1 if dow >= 5 else 0,
        "is_summer": 1 if month in (6, 7, 8, 9) else 0,
        "sin_doy": np.sin(2 * np.pi * doy / 365.25),
        "cos_doy": np.cos(2 * np.pi * doy / 365.25),
        "sin_dow": np.sin(2 * np.pi * dow / 7.0),
        "cos_dow": np.cos(2 * np.pi * dow / 7.0),
    }
    # 組合負載模型單筆特徵列
    load_row = {
        **cal,
        "lag_1": float(lag_1), "lag_2": float(lag_2),
        "lag_7": float(lag_7), "lag_14": float(lag_14),
        "roll_mean_7": float(rm7), "roll_std_7": float(rs7),
        "diff_1_7": float(lag_1) - float(lag_7),
    }
    # 組合供電模型單筆特徵列
    sup_row = {
        **cal,
        "sup_lag_1": float(sup_lag_1), "sup_lag_2": float(sup_lag_2),
        "sup_lag_7": float(sup_lag_7), "sup_lag_14": float(sup_lag_14),
        "sup_roll_mean_7": float(sup_rm7), "sup_roll_std_7": float(sup_rs7),
        "sup_diff_1_7": float(sup_lag_1) - float(sup_lag_7),
    }
    return dt, pd.DataFrame([load_row])[LOAD_COLS], pd.DataFrame([sup_row])[SUP_COLS]


def make_scenario_chart(dt, lag_14, lag_7, lag_2, lag_1, pred_load, supply_used, pred_supply, is_override):
    # 準備長條圖資料：前 14/7/2/1 日負載與目標日預測負載
    labels = ["兩週前\n(lag_14)", "上週同日\n(lag_7)", "前 2 日\n(lag_2)", "昨日\n(lag_1)", f"預測目標\n{dt.strftime('%m/%d')}"]
    vals = [lag_14, lag_7, lag_2, lag_1, pred_load]
    colors = ["#64748B", "#64748B", "#475569", "#334155", "#D1495B"]

    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    x = np.arange(len(labels))
    ax.bar(x, vals, color=colors, width=0.52, zorder=3)

    # 誤差線
    ax.errorbar(
        [4], [pred_load], yerr=[[LOAD_MAE], [LOAD_MAE]],
        fmt="none", ecolor="#0F172A", elinewidth=2, capsize=6, zorder=4,
        label=f"負載 ±MAE 區間 (±{LOAD_MAE:.1f})",
    )

    # 供電能力線
    sup_label = f"手動模擬供電: {supply_used:.1f} 萬瓩" if is_override else f"模型預測供電: {pred_supply:.1f} 萬瓩"
    ax.axhline(supply_used, color="#0284C7", linestyle="--", linewidth=2, zorder=2, label=sup_label)

    # 數值標籤避開誤差線與供電虛線
    for i, v in enumerate(vals):
        y_text = (v + LOAD_MAE + 60) if i == 4 else (v + 60)
        if abs(y_text - supply_used) < 120:
            y_text = supply_used + 70 if v >= supply_used - 120 else v - 140
        ax.text(i, y_text, f"{v:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0F172A")

    # 調整座標軸範圍、標籤與圖例位置
    y_top = max(max(vals) + 260, pred_load + LOAD_MAE + 260, supply_used + 260) * 1.03
    y_bot = max(min(min(vals) * 0.78, 2000), 1500)
    ax.set_ylim(y_bot, y_top)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, color="#0F172A")
    ax.tick_params(axis="y", colors="#0F172A")
    ax.set_ylabel("萬瓩 (10 MW)", color="#0F172A")
    ax.set_title(f"{dt.strftime('%Y-%m-%d')} (週{WEEKDAY_ZH[dt.weekday()]}) 雙模型預測與供電能力對照", color="#0F172A", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2,
        frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.5,
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    return fig


def predict_scenario(
    date_str, lag_1, lag_2, lag_7, lag_14, rm7, rs7,
    sup_lag_1, sup_lag_2, sup_lag_7, sup_lag_14, sup_rm7, sup_rs7,
    override_enable, override_supply,
):
    # 檢查輸入數值合法性並建立特徵表
    try:
        nums = [lag_1, lag_2, lag_7, lag_14, rm7, sup_lag_1, sup_lag_2, sup_lag_7, sup_lag_14, sup_rm7]
        if any(v is None for v in nums) or min(nums) <= 0:
            raise ValueError("各負載與供電能力欄位必須為正數。")
        if rs7 is None or rs7 < 0 or sup_rs7 is None or sup_rs7 < 0:
            raise ValueError("標準差不可為負數。")
        dt, X_load, X_sup = build_feature_rows(
            date_str, lag_1, lag_2, lag_7, lag_14, rm7, rs7,
            sup_lag_1, sup_lag_2, sup_lag_7, sup_lag_14, sup_rm7, sup_rs7,
        )
    except ValueError as e:
        return (
            f"<div class='result-card' style='padding:14px;border-radius:10px;background:#FEE2E2;color:#991B1B;border:1px solid #FCA5A5;'>"
            f"<b>輸入錯誤：</b>{e}（日期格式：YYYY-MM-DD）</div>",
            None,
        )

    # 執行雙模型預測；若勾選手動覆蓋則改用滑桿供電值
    pred_load = float(LOAD_MODEL.predict(X_load)[0])
    pred_supply = float(SUPPLY_MODEL.predict(X_sup)[0])
    supply_used = float(override_supply) if override_enable else pred_supply
    supply_title = "手動模擬供電能力" if override_enable else "模型預測供電能力"
    supply_sub = f"模型原預估：{pred_supply:,.1f} 萬瓩" if override_enable else f"±MAE：{SUP_MAE:.1f} 萬瓩"

    # 計算備轉容量、備轉容量率與對應燈號
    reserve_cap = supply_used - pred_load
    reserve_rate = (reserve_cap / pred_load) * 100.0
    lamp_text, bg_color, fg_color, lamp_note = classify_reserve_risk(reserve_cap, reserve_rate)
    wk_tag = "週末" if dt.weekday() >= 5 else "平日"
    season_tag = "夏月 (6-9月)" if dt.month in (6, 7, 8, 9) else "非夏月"

    # 產生 HTML 預測結果摘要卡片
    html = f"""
    <div class="result-card" style="border:1px solid #CBD5E1;border-radius:12px;padding:18px;background:#FFFFFF;color:#0F172A;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;border-bottom:1px solid #E2E8F0;padding-bottom:10px;">
        <div>
          <div style="font-size:14px;color:#0F172A;">預測日期：<b>{dt.strftime('%Y-%m-%d')}（週{WEEKDAY_ZH[dt.weekday()]}／{wk_tag}／{season_tag}）</b></div>
          <div style="font-size:12px;color:#475569;margin-top:2px;">負載模型：{LOAD_NAME}｜供電模型：{SUP_NAME}</div>
        </div>
        <span style="padding:6px 14px;border-radius:999px;background:{bg_color};color:{fg_color};font-weight:700;font-size:14px;border:1px solid {fg_color}40;">
          {lamp_text}
        </span>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:10px;margin-top:14px;">
        <div style="background:#F8FAFC;padding:12px;border-radius:8px;border:1px solid #CBD5E1;">
          <div style="font-size:12px;color:#475569;font-weight:600;">預測尖峰負載</div>
          <div style="font-size:22px;font-weight:700;color:#B91C1C;margin-top:2px;">{pred_load:,.1f} <span style="font-size:12px;font-weight:500;color:#334155;">萬瓩</span></div>
          <div style="font-size:11px;color:#475569;margin-top:2px;">±MAE：{pred_load - LOAD_MAE:,.1f} ～ {pred_load + LOAD_MAE:,.1f}</div>
        </div>
        <div style="background:#F8FAFC;padding:12px;border-radius:8px;border:1px solid #CBD5E1;">
          <div style="font-size:12px;color:#475569;font-weight:600;">{supply_title}</div>
          <div style="font-size:22px;font-weight:700;color:#0369A1;margin-top:2px;">{supply_used:,.1f} <span style="font-size:12px;font-weight:500;color:#334155;">萬瓩</span></div>
          <div style="font-size:11px;color:#475569;margin-top:2px;">{supply_sub}</div>
        </div>
        <div style="background:#F8FAFC;padding:12px;border-radius:8px;border:1px solid #CBD5E1;">
          <div style="font-size:12px;color:#475569;font-weight:600;">預估備轉容量</div>
          <div style="font-size:22px;font-weight:700;color:#0F172A;margin-top:2px;">{reserve_cap:,.1f} <span style="font-size:12px;font-weight:500;color:#334155;">萬瓩</span></div>
          <div style="font-size:11px;color:#475569;margin-top:2px;">供電 − 負載</div>
        </div>
        <div style="background:#F8FAFC;padding:12px;border-radius:8px;border:1px solid #CBD5E1;">
          <div style="font-size:12px;color:#475569;font-weight:600;">預估備轉容量率</div>
          <div style="font-size:22px;font-weight:700;color:{fg_color};margin-top:2px;">{reserve_rate:.2f}%</div>
          <div style="font-size:11px;color:#475569;margin-top:2px;">{lamp_note}</div>
        </div>
      </div>
      <div style="font-size:11.5px;color:#475569;margin-top:12px;line-height:1.5;">
        ※ 單位換算：1 萬瓩 = 10 MW。供電燈號門檻為常見參考值，實際定義請以台電官網最新公告為準。
      </div>
    </div>
    """
    fig = make_scenario_chart(dt, lag_14, lag_7, lag_2, lag_1, pred_load, supply_used, pred_supply, override_enable)
    return html, fig


def apply_preset(preset_name: str):
    # 從 model_meta.json 帶入指定情境的預設輸入欄位
    p = PRESETS[preset_name]
    note_md = f"**已載入情境「{preset_name}」**：{p['note']}"
    return (
        p["date"],
        p["lag_1"], p["lag_2"], p["lag_7"], p["lag_14"], p["roll_mean_7"], p["roll_std_7"],
        p["sup_lag_1"], p["sup_lag_2"], p["sup_lag_7"], p["sup_lag_14"], p["sup_roll_mean_7"], p["sup_roll_std_7"],
        False, p["sup_roll_mean_7"], note_md,
    )

def autofill_from_date(date_str: str):
    # 檢查日期字串是否有效且在允許範圍內，否則不更新欄位
    if not date_str:
        return [gr.update()] * 16
    try:
        dt = pd.Timestamp(str(date_str).strip()[:10])
    except Exception:
        return [gr.update()] * 16

    if not (pd.Timestamp("2025-01-15") <= dt <= pd.Timestamp("2026-11-30")):
        return [gr.update()] * 16

    # 嚴格只取目標日前的歷史資料（防資料洩漏）
    l1 = float(LOAD_SERIES.loc[dt - pd.Timedelta(days=1)])
    l2 = float(LOAD_SERIES.loc[dt - pd.Timedelta(days=2)])
    l7 = float(LOAD_SERIES.loc[dt - pd.Timedelta(days=7)])
    l14 = float(LOAD_SERIES.loc[dt - pd.Timedelta(days=14)])
    l_win = LOAD_SERIES.loc[dt - pd.Timedelta(days=7):dt - pd.Timedelta(days=1)]
    l_rm7, l_rs7 = round(float(l_win.mean()), 1), round(float(l_win.std()), 1)

    # 計算供電能力前 1/2/7/14 日與近 7 日統計特徵
    s1 = float(SUP_SERIES.loc[dt - pd.Timedelta(days=1)])
    s2 = float(SUP_SERIES.loc[dt - pd.Timedelta(days=2)])
    s7 = float(SUP_SERIES.loc[dt - pd.Timedelta(days=7)])
    s14 = float(SUP_SERIES.loc[dt - pd.Timedelta(days=14)])
    s_win = SUP_SERIES.loc[dt - pd.Timedelta(days=7):dt - pd.Timedelta(days=1)]
    s_rm7, s_rs7 = round(float(s_win.mean()), 1), round(float(s_win.std()), 1)

    # 若目標日在原始資料中存在，顯示當日實際值供對照
    if dt in LOAD_SERIES.index:
        act_l = float(LOAD_SERIES.loc[dt])
        act_s = float(SUP_SERIES.loc[dt])
        note_md = f"**已載入日期「{dt.strftime('%Y-%m-%d')}」**：自動帶入前 1～14 日歷史數值（當日實際負載 {act_l:,.1f} / 供電 {act_s:,.1f} 萬瓩）"
    else:
        note_md = f"**已載入日期「{dt.strftime('%Y-%m-%d')}」**：資料集隔日預估，已自動帶入前 1～14 日歷史數值"

    return (
        dt.strftime("%Y-%m-%d"),
        round(l1, 1), round(l2, 1), round(l7, 1), round(l14, 1), l_rm7, l_rs7,
        round(s1, 1), round(s2, 1), round(s7, 1), round(s14, 1), s_rm7, s_rs7,
        False, s_rm7, note_md,
    )

def run_backtest(selected_date: str):
    # 查詢留出測試集中所選日期的實際值與預測值
    matched = TEST_DF[TEST_DF["date"] == selected_date]
    if matched.empty:
        return ("<div style='color:#991B1B;'>找不到該日期資料。</div>", None)
    r = matched.iloc[0]
    y_l, p_l, e_l = float(r["y_load"]), float(r["pred_load"]), float(r["error_load"])
    y_s, p_s, e_s = float(r["y_supply"]), float(r["pred_supply"]), float(r["error_supply"])
    rr_act = float(r["reserve_rate_actual"])
    rr_est = (p_s - p_l) / p_l * 100.0

    # 分別取得實際與預估的供電燈號顏色
    _, bg_a, fg_a, _ = classify_reserve_risk(y_s - y_l, rr_act)
    _, bg_e, fg_e, _ = classify_reserve_risk(p_s - p_l, rr_est)

    # 產生回測結果摘要卡片 HTML
    html = f"""
    <div class="result-card" style="border:1px solid #CBD5E1;border-radius:12px;padding:16px;background:#FFFFFF;color:#0F172A;">
      <div style="font-size:14px;color:#0F172A;margin-bottom:10px;border-bottom:1px solid #E2E8F0;padding-bottom:6px;">
        <b>回測日期：{selected_date}（週{WEEKDAY_ZH[r['dt'].weekday()]}）</b>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;">
        <div style="background:#F8FAFC;padding:11px;border-radius:8px;border:1px solid #CBD5E1;">
          <div style="font-size:12px;color:#475569;font-weight:600;">尖峰負載（實際 vs 預測）</div>
          <div style="font-size:19px;font-weight:700;color:#0F172A;margin-top:2px;">{y_l:,.1f} <span style="font-size:13px;color:#64748B;">vs</span> <span style="color:#B91C1C;">{p_l:,.1f}</span></div>
          <div style="font-size:11.5px;color:#475569;margin-top:2px;">誤差：{e_l:+.1f} 萬瓩（{abs(e_l)/y_l*100:.2f}%）</div>
        </div>
        <div style="background:#F8FAFC;padding:11px;border-radius:8px;border:1px solid #CBD5E1;">
          <div style="font-size:12px;color:#475569;font-weight:600;">供電能力（實際 vs 預測）</div>
          <div style="font-size:19px;font-weight:700;color:#0F172A;margin-top:2px;">{y_s:,.1f} <span style="font-size:13px;color:#64748B;">vs</span> <span style="color:#0369A1;">{p_s:,.1f}</span></div>
          <div style="font-size:11.5px;color:#475569;margin-top:2px;">誤差：{e_s:+.1f} 萬瓩（{abs(e_s)/y_s*100:.2f}%）</div>
        </div>
        <div style="background:#F8FAFC;padding:11px;border-radius:8px;border:1px solid #CBD5E1;">
          <div style="font-size:12px;color:#475569;font-weight:600;">備轉容量率（實際 vs 雙模型預估）</div>
          <div style="margin-top:6px;display:flex;gap:6px;flex-wrap:wrap;">
            <span style="padding:3px 10px;border-radius:999px;background:{bg_a};color:{fg_a};font-weight:700;font-size:12.5px;border:1px solid {fg_a}40;">實際 {rr_act:.2f}%</span>
            <span style="padding:3px 10px;border-radius:999px;background:{bg_e};color:{fg_e};font-weight:700;font-size:12.5px;border:1px solid {fg_e}40;">預估 {rr_est:.2f}%</span>
          </div>
        </div>
      </div>
    </div>
    """

    # 截取選定日期前後各 14 天的趨勢資料並繪製折線圖
    win = TEST_DF[(TEST_DF["dt"] >= r["dt"] - pd.Timedelta(days=14)) & (TEST_DF["dt"] <= r["dt"] + pd.Timedelta(days=14))]
    fig, ax = plt.subplots(figsize=(8.6, 4.1), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.plot(win["dt"], win["y_supply"], marker="^", markersize=3.5, linewidth=1.7, color="#0284C7", label="實際供電能力")
    ax.plot(win["dt"], win["pred_supply"], linestyle="--", linewidth=1.5, color="#38BDF8", label="預測供電能力")
    ax.plot(win["dt"], win["y_load"], marker="o", markersize=3.8, linewidth=1.9, color="#1D3557", label="實際尖峰負載")
    ax.plot(win["dt"], win["pred_load"], linestyle="--", linewidth=1.6, color="#E76F51", label="預測尖峰負載")
    ax.axvline(r["dt"], color="#64748B", linestyle=":", linewidth=1.6, label=f"選取日 {selected_date}")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8.5, color="#0F172A")
    ax.tick_params(axis="y", colors="#0F172A")
    ax.set_ylabel("萬瓩 (10 MW)", color="#0F172A")
    ax.set_title(f"{selected_date} 前後 14 日雙模型實際與預測趨勢對照", color="#0F172A", pad=12)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3,
        frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.2,
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.26)
    return html, fig


def build_model_info_md() -> str:
    # 產生 Markdown 模型比較表
    def make_tbl(models, best_name):
        lines = [
            "| 模型名稱 | 交叉驗證 CV MAE | 測試集 MAE | 測試集 RMSE | 測試集 MAPE | 測試集 R² |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for m in models:
            mark = " ★" if m["Model"] == best_name else ""
            lines.append(
                f"| {m['Model']}{mark} | {m['CV_MAE']:.2f} | {m['Test_MAE']:.2f} | "
                f"{m['Test_RMSE']:.2f} | {m['Test_MAPE']:.2f}% | {m['Test_R2']:.4f} |"
            )
        return "\n".join(lines)

    # 列出測試集中負載誤差最大的前 5 天
    top_err = TEST_DF.nlargest(5, "abs_error_load")[["date", "y_load", "pred_load", "error_load"]]
    err_lines = "\n".join(
        f"- `{r.date}`：實際 **{r.y_load:.1f}** vs. 預測 **{r.pred_load:.1f}**（誤差 `{r.error_load:+.1f}` 萬瓩）"
        for r in top_err.itertuples()
    )
    return f"""
### 資料來源與防洩漏設計
- **資料集**：台灣電力公司過去電力供需資訊（`{META['data_source']}`，政府資料開放平臺授權條款第 1 版）
- **資料區間**：`{META['data_range']}`（原始 `{META['total_rows_raw']}` 筆；建立 `lag_14` 後訓練 `{META['train_rows']}` 筆、留出測試 `{META['test_rows']}` 筆，切分日 `{META['split_date']}`）
- **排除欄位**：不使用當日 `備轉容量`、`備轉容量率`、各機組出力，並排除缺漏 29 筆且含帳務校正落差之 `工業用電` / `民生用電`。

### 模型一：尖峰負載預測（單位：萬瓩，★ 為最佳模型）
{make_tbl(META['load_all_models'], LOAD_NAME)}

### 模型二：淨尖峰供電能力預測（單位：萬瓩，★ 為最佳模型）
{make_tbl(META['supply_all_models'], SUP_NAME)}

### 尖峰負載測試集誤差最大前 5 日
{err_lines}

### 開源套件與聲明
本系統使用 Python、`scikit-learn`、`pandas`、`numpy`、`matplotlib`、`joblib` 與 `Gradio` 自行訓練與建立，未使用任何 LLM、RAG 或外部 Chat API。
"""


# =========================
# 建立 Gradio 介面 (強制淺色)
# =========================
default_key = "資料隔日預估 (2026-11-30)"
dp = PRESETS[default_key]

with gr.Blocks(title="台灣每日尖峰電力負載與供電能力預測系統", css=CUSTOM_CSS, theme=gr.themes.Soft()) as demo:
    # 系統標題與簡介
    gr.Markdown(
        """
        # 台灣每日尖峰電力負載與供電能力雙模型預測系統
        基於政府資料開放平臺 **台電過去電力供需資訊 (`data.gov.tw/dataset/19995`)** 自行訓練兩組輕量化迴歸模型，分別預測**隔日尖峰負載**與**淨尖峰供電能力**，並支援手動覆蓋供電能力進行 What-if 風險模擬。
        """
    )

    with gr.Tabs():
        # 分頁一：雙模型預測與 What-if 模擬
        with gr.Tab("隔日雙模型預測與情境模擬"):
            gr.Markdown("**快速帶入真實歷史情境**（點擊自動更新左側負載與供電欄位）：")
            with gr.Row():
                btn_s1 = gr.Button("夏季高溫平日")
                btn_s2 = gr.Button("冬季一般平日")
                btn_s3 = gr.Button("夏季一般週末")
                btn_s4 = gr.Button("資料隔日預估 (2026-11-30)", variant="secondary")
            preset_note = gr.Markdown(f"**預設情境「{default_key}」**：{dp['note']}")

            with gr.Row():
                with gr.Column(scale=1):
                    # 原生 HTML 日期選擇器（鎖定可選範圍）
                    gr.HTML(
                        f"""
                        <div style="margin-bottom: 6px;">
                        <label for="date_picker_ui" style="display:block; font-size:0.875rem; font-weight:600; color:#374151; margin-bottom:6px;">
                            預測目標日期
                        </label>
                        <input type="date" id="date_picker_ui" value="{dp["date"]}"
                                min="2025-01-15" max="2026-11-30"
                                style="width:100%; padding:10px 12px; border:1px solid #d1d5db; border-radius:8px; background:#ffffff; color:#111827; font-size:0.95rem; box-sizing:border-box;" />
                        <div style="font-size:0.78rem; color:#6b7280; margin-top:4px;">
                            可選範圍：2025-01-15 ~ 2026-11-30（其餘日期已鎖定；預設隔日預估為 2026-11-30）
                        </div>
                        </div>
                        """
                    )
                    # 隱藏的文字框，用於 JS 與 Python 後端同步日期
                    in_date = gr.Textbox(value=dp["date"], elem_id="in_date_hidden", container=False)
                    # 負載歷史輸入折疊區塊
                    with gr.Accordion("尖峰負載歷史輸入（模型一：預測用電需求）", open=True):
                        with gr.Row():
                            in_l1 = gr.Number(label="前 1 日負載 lag_1", value=dp["lag_1"])
                            in_l2 = gr.Number(label="前 2 日負載 lag_2", value=dp["lag_2"])
                        with gr.Row():
                            in_l7 = gr.Number(label="上週同日 lag_7", value=dp["lag_7"])
                            in_l14 = gr.Number(label="兩週前同日 lag_14", value=dp["lag_14"])
                        with gr.Row():
                            in_rm7 = gr.Number(label="近 7 日平均負載", value=dp["roll_mean_7"])
                            in_rs7 = gr.Number(label="近 7 日標準差", value=dp["roll_std_7"])

                    # 供電歷史輸入折疊區塊
                    with gr.Accordion("供電能力歷史輸入（模型二：預測供電能力）", open=False):
                        with gr.Row():
                            in_s1 = gr.Number(label="前 1 日供電 sup_lag_1", value=dp["sup_lag_1"])
                            in_s2 = gr.Number(label="前 2 日供電 sup_lag_2", value=dp["sup_lag_2"])
                        with gr.Row():
                            in_s7 = gr.Number(label="上週同日供電 sup_lag_7", value=dp["sup_lag_7"])
                            in_s14 = gr.Number(label="兩週前供電 sup_lag_14", value=dp["sup_lag_14"])
                        with gr.Row():
                            in_srm7 = gr.Number(label="近 7 日平均供電", value=dp["sup_roll_mean_7"])
                            in_srs7 = gr.Number(label="近 7 日供電標準差", value=dp["sup_roll_std_7"])

                    # 手動模擬供電能力控制項
                    in_override_en = gr.Checkbox(label="手動覆蓋供電能力（模擬機組歲修 / 故障）", value=False)
                    in_override_val = gr.Slider(
                        minimum=2800, maximum=5200, step=10, value=dp["sup_roll_mean_7"],
                        label="手動模擬供電能力 (萬瓩)",
                    )
                    btn_predict = gr.Button("開始雙模型預測", variant="primary")

                with gr.Column(scale=1):
                    # 右側輸出：結果卡片與對照圖
                    out_html = gr.HTML()
                    out_plot = gr.Plot(show_label=False)

            input_fields = [
                in_date, in_l1, in_l2, in_l7, in_l14, in_rm7, in_rs7,
                in_s1, in_s2, in_s7, in_s14, in_srm7, in_srs7,
                in_override_en, in_override_val,
            ]
            # JS：後端更新日期時同步回 HTML 日期選擇器
            sync_date_js = """
            (val) => {
                const picker = document.getElementById('date_picker_ui');
                if (picker && val) {
                    picker.value = String(val).trim().slice(0, 10);
                }
            }
            """
            # JS：監聽 HTML 日期選擇器變更並寫回隱藏的 in_date
            bind_date_js = """
            () => {
                const picker = document.getElementById('date_picker_ui');
                if (!picker || picker.dataset.bound) return;
                picker.dataset.bound = '1';
                picker.addEventListener('change', () => {
                    const el = document.querySelector('#in_date_hidden textarea, #in_date_hidden input');
                    if (!el) return;
                    const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
                    const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;
                    setter.call(el, picker.value);
                    el.dispatchEvent(new Event('input', { bubbles: true }));
                });
            }
            """

            # 綁定 4 個情境按鈕：帶入數值 → 同步日曆 → 執行預測
            btn_s1.click(fn=lambda: apply_preset("夏季高溫平日"), outputs=input_fields + [preset_note]).then(
                fn=None, inputs=[in_date], js=sync_date_js
            ).then(fn=predict_scenario, inputs=input_fields, outputs=[out_html, out_plot])

            btn_s2.click(fn=lambda: apply_preset("冬季一般平日"), outputs=input_fields + [preset_note]).then(
                fn=None, inputs=[in_date], js=sync_date_js
            ).then(fn=predict_scenario, inputs=input_fields, outputs=[out_html, out_plot])

            btn_s3.click(fn=lambda: apply_preset("夏季一般週末"), outputs=input_fields + [preset_note]).then(
                fn=None, inputs=[in_date], js=sync_date_js
            ).then(fn=predict_scenario, inputs=input_fields, outputs=[out_html, out_plot])

            btn_s4.click(fn=lambda: apply_preset("資料隔日預估 (2026-11-30)"), outputs=input_fields + [preset_note]).then(
                fn=None, inputs=[in_date], js=sync_date_js
            ).then(fn=predict_scenario, inputs=input_fields, outputs=[out_html, out_plot])

            # 綁定日期變更事件：自動從 CSV 帶入歷史數值並重新預測
            in_date.change(
                fn=autofill_from_date,
                inputs=[in_date],
                outputs=input_fields + [preset_note],
            ).then(
                fn=predict_scenario,
                inputs=input_fields,
                outputs=[out_html, out_plot],
            )

            # 綁定手動預測按鈕與頁面初始載入事件
            btn_predict.click(fn=predict_scenario, inputs=input_fields, outputs=[out_html, out_plot])
            demo.load(fn=None, js=FORCE_LIGHT_JS)
            demo.load(fn=None, js=bind_date_js)
            demo.load(fn=predict_scenario, inputs=input_fields, outputs=[out_html, out_plot])

        # 分頁二：留出測試集回測查詢
        with gr.Tab("歷史測試集回測 (2026/07-11)"):
            gr.Markdown("選擇留出測試集日期，一次檢視**尖峰負載**與**供電能力**雙模型的預測準確度與備轉燈號對照。")
            with gr.Row():
                bt_date = gr.Dropdown(choices=TEST_DF["date"].tolist(), value="2026-07-22", label="選擇回測日期", scale=2)
                btn_bt = gr.Button("查詢回測結果", variant="primary", scale=1)
            bt_html = gr.HTML()
            bt_plot = gr.Plot(show_label=False)
            btn_bt.click(fn=run_backtest, inputs=[bt_date], outputs=[bt_html, bt_plot])
            demo.load(fn=run_backtest, inputs=[bt_date], outputs=[bt_html, bt_plot])

        # 分頁三：模型評估表與資料說明
        with gr.Tab("模型資訊與資料說明"):
            gr.Markdown(build_model_info_md())


if __name__ == "__main__":
    # 讀取 Render 指定的 PORT 環境變數，並綁定 0.0.0.0 供外部連線
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)