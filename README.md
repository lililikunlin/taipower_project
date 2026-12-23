---
title: Taiwan Peak Power Load & Supply Predictor
emoji: ⚡
colorFrom: blue
colorTo: red
sdk: gradio
app_file: app.py
pinned: false
python_version: "3.11"
---

# 台灣每日尖峰電力負載與供電能力雙模型預測系統

本專案使用政府資料開放平臺「台灣電力公司過去電力供需資訊」（`[https://data.gov.tw/dataset/19995](https://data.gov.tw/dataset/19995)`），訓練兩組輕量化迴歸模型分別預測隔日**尖峰負載（萬瓩）**與**淨尖峰供電能力（萬瓩）**，並提供互動式備轉容量率與供電燈號情境模擬（支援手動覆蓋供電能力測試）。

## 專案檔案說明
- `001.csv`：原始下載資料（2025-01-01 ~ 2026-11-29，共 698 筆）
- `train.py`：資料前處理、特徵工程、`TimeSeriesSplit` 調參與雙模型比較，匯出模型與 6 張報告圖表
- `app.py`：Gradio 互動網站主程式（含雙模型預測與情境模擬、測試集回測、模型資訊三分頁）
- `best_load_model.joblib`：尖峰負載預測最佳模型（Ridge, alpha=3.0）
- `best_supply_model.joblib`：淨尖峰供電能力預測最佳模型（Ridge, alpha=30.0）
- `model_meta.json`：雙模型評估指標、特徵欄位清單與情境預設值
- `test_predictions.csv`：留出測試集（2026-07-01 ~ 2026-11-29）雙模型預測明細
- `outputs/`：可直接插入專題 PDF 報告的 6 張高解析度圖表

## 本機執行步驟（Windows / VS Code）
```bash
pip install -r requirements.txt
python train.py
python app.py