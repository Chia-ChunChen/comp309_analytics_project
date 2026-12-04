# COMP309 Group Project #2 — PowerPoint Outline (LR vs. DT)

**Project Topic:** Toronto Bicycle Theft Recovery Prediction & Flask API Deployment  
**Team:** Group 5 (Po-Kai Chao, Chia Chun Chen, Ruifeng Jin, Huiyu Ren, Xinya Tang)  
**Strategy:** 簡報共 **12 頁主投影片 + 2 頁附錄（Appendix）**。精簡基礎資料介紹，將篇幅聚焦於 **Logistic Regression 與 Decision Tree 雙模型設計、比較評估與 Flask 實作部署**；同時將書面評分所需的欄位表與 K-Means 分群放進附錄，確保上台節奏俐落且書面分數不漏接。

---

## 一、 PowerPoint 投影片大綱（12 頁主軸 + 2 頁附錄）

### 區塊 1：開場與整體架構（2 頁）

#### Slide 1: Title Slide
* **內容**：專案名稱（Toronto Bicycle Theft Recovery Prediction）、課程代號（COMP309 Data Warehousing and Predictive Analytics）、Group 5 五位組員姓名。

#### Slide 2: Executive Summary & End-to-End Solution
* **商業問題**：協助多倫多警局強化防盜部署，並協助民眾評估單車防盜與報案風險。
* **核心成果摘要**：
  * 清理後有效資料共 40,610 筆，找回率僅 **0.79%**（極度類別不平衡）。
  * 比較 **Logistic Regression** 與 **Tuned Decision Tree** 兩個分類模型並選出最佳模型（待填入勝出模型名稱與關鍵指標）。
  * 完成 `pickle` 序列化與 Flask 雙介面部署（HTML 網頁表單 + Postman REST API）。
* **端到端架構圖**：`Raw CSV → Cleaning & Feature Eng. → Pipeline & LR vs. DT → Pickle (.pkl) → Flask API → HTML / Postman`。
* **技術清單（Tech Stack）**：Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Pickle, Flask, HTML/Jinja2, Postman。

---

### 區塊 2：資料清理與特徵工程（2 頁精簡）

#### Slide 3: Data Cleaning: Removing `UNKNOWN` & Data Leakage
* **為何移除 `UNKNOWN` 狀態（654 筆，佔 1.58%）**：
  * **二元分類目標需求**：本專案預測 `STOLEN (0)` vs. `RECOVERED (1)`，`UNKNOWN` 無標準答案（No ground-truth label）。
  * **避免標籤雜訊（Label Noise）**：在找回率不到 1% 的極度不平衡資料中，猜測或強制歸類會嚴重污染模型。
  * **與資料洩漏高度重疊**：654 筆中有 **420 筆（64.2%）** 屬於事後建檔罪名，光 `PROPERTY - FOUND` 就佔 404 筆（路邊撿到無主棄車）。
* **移除事後建檔的 Data Leakage（147 筆）**：
  * 排除 5 類事後建檔罪名（`PROPERTY - FOUND`、`PROPERTY - RECOVERED`、`POSSESSION PROPERTY OBC UNDER/OVER`、`TRAFFICKING PROPERTY OBC UNDER`）。
  * **清理前後影響**：`Outside` 找回率從 **1.36% → 0.88%**，`House`（**1.03%**）躍升為最高（約為 `Apartment` 0.68% 的 1.5 倍）。
* **建議圖表**：放入 **Evidence 2（清理前後各場所找回率對比長條圖）**。

#### Slide 4: Feature Selection, Engineering & Constraints
* **最終採用的 7 個特徵**：
  * 數值特徵：`BIKE_COST`、`BIKE_SPEED`、`OCC_HOUR`、`OCC_YEAR`、`REPORT_DELAY_HOURS`（衍生特徵）。
  * 類別特徵：`PREMISES_TYPE`、`BIKE_TYPE`。
* **核心特徵發現**：
  * Decision Tree 特徵重要度排行。
  * **衍生特徵亮點 `REPORT_DELAY_HOURS`**：找回單車報案明顯更快（中位數 **13 小時 vs. 23 小時**；0–6 小時報案找回率 1.32%，超過 48 小時降至 0.60%）。
* **建議圖表**：放入 **Step 5.4（加入 `REPORT_DELAY_HOURS` 前後 CV 分數對比圖）**。
* **Assumptions & Constraints（精簡方框條列 4 點）**：
  1. 警方為保護隱私已將座標偏移至最近路口，不可對應特定地址。
  2. 資料為民眾初步報案紀錄，未必完全核實。
  3. 缺乏總單車數量與騎乘人口基數，結果僅反映「報案案件」而非真實失竊風險。
  4. 報案速度與找回率屬統計關聯，非直接因果關係（資料涵蓋至 2025 年）。

---

### 區塊 3：模型設計與比較評估（4 頁核心）

#### Slide 5: Modeling Pipeline & Handling Class Imbalance
* **資料切分**：80% 訓練集 / 20% 未見過測試集，採用分層抽樣（`stratify=y`, `random_state=99`）確保兩邊維持相同的 0.79% 找回比例。
* **統一前處理管線（`ColumnTransformer` + `Pipeline`）**：
  * 數值欄位：`SimpleImputer(strategy='median')` → `StandardScaler()`。
  * 類別欄位：`SimpleImputer(strategy='constant', fill_value='Unknown')` → `OneHotEncoder(handle_unknown='ignore')`。
* **解決嚴重類別不平衡**：採用 **`class_weight='balanced'`**，提高少數類別（`RECOVERED`）的誤判懲罰權重，避免模型全部猜 0 騙取 99.2% 的假高準確率。

#### Slide 6: Model Building & Tuning: Logistic Regression & Decision Tree
* **Model 1 — Logistic Regression（線性基準模型）**：
  * 透過 Sigmoid 函數輸出機率，搭配 `StandardScaler` 與 `class_weight='balanced'`，具備高可解釋性。
* **Model 2 — Decision Tree（非線性模型 + 剪枝優化）**：
  * 以 `criterion='entropy'` 作為分裂準則，透過 **10-Fold Stratified Cross-Validation** 測試 `max_depth` 1–10，選出最佳深度防止 Overfitting。
* **建議圖表**：放入 **Decision Tree Train vs. CV F1 剪枝曲線圖**。

#### Slide 7: Model Evaluation: Metrics Comparison & ROC Curve
* **2 模型績效比較總表（Unseen Test Set）**：
  * 比較 **Logistic Regression** vs. **Tuned Decision Tree**。
  * 欄位：`Model` | `CV ROC AUC` | `Test ROC AUC` | `Test Accuracy` | `Test Recall` | `Test Precision` | `Test F1`（執行 `train_and_export_model.py` 後直接填入）。
* **建議圖表**：放入 **雙模型 ROC 曲線比較圖（Combined ROC Curve）**，評估未見過測試集上的 Sensitivity vs. 1-Specificity 表現。

#### Slide 8: Confusion Matrices & Final Model Selection
* **建議圖表**：左右並排 **Logistic Regression 與 Decision Tree 在測試集的 Confusion Matrix 熱力圖**。
* **業務角度取捨（Accuracy vs. Recall Trade-off）**：
  * 在極度不平衡的失竊找回預測中，單看 Accuracy 沒有意義；我們更重視 **ROC AUC 與 Recall**，確保系統能有效辨識具高找回潛力的案件。
* **最終推薦模型**：明確宣告勝出模型（Test ROC AUC 最高者）並總結選擇理由，準備進入部署階段。

---

### 區塊 4：工程實作與 Flask 部署（3 頁核心）

#### Slide 9: Deployment Architecture & Model Serialization
* **離線訓練 vs. 線上推論分離架構**：
  * `train_and_export_model.py` 訓練完成後，使用 **`pickle.dump()`** 將 `Preprocessor + Best Model + Feature List` 打包存成單一檔案 **`bike_best_model.pkl`**。
  * `app_bike.py` 啟動時透過 **`pickle.load()`** 反序列化載入記憶體待命。
* **工程技術亮點**：將整個 `Pipeline` 一起封裝，徹底避免網頁送入「單筆資料」時發生 `StandardScaler` 標準差為 0 或 `pd.get_dummies` 欄位缺失的部署地雷。

#### Slide 10: Implementation: Flask API & HTML Web Frontend
* **雙介面路由設計（`app_bike.py`）**：
  * `GET /`：渲染 `templates/index.html` 網頁輸入表單。
  * `POST /result`：接收表單數值、呼叫模型推論並渲染 `templates/result.html`。
  * `POST /predict`：接收 JSON（支援單筆與多筆批次）並回傳 JSON 預測結果。
* **建議圖表**：附上 **網頁輸入表單（`index.html`）** 與 **預測結果頁（`result.html`）** 實測截圖。

#### Slide 11: API Verification (Postman) & Live Demo Plan
* **Postman 實測驗證**：
  * 展示使用未參與訓練的測試資料（`sample_test_cases.json`）對 `http://localhost:12345/predict` 送出 `POST` 請求並回傳 `200 OK` JSON 的截圖（同時作為現場 Live Demo 備援）。
* **Live Demo 3 步驟預告**：
  1. 核心程式碼快速導覽（清理、LR vs. DT 比較、`pickle` 存檔）。
  2. Anaconda Prompt 啟動 `app_bike.py` 伺服器。
  3. 透過瀏覽器 HTML 表單與 Postman 即時測試兩組反差案例（高找回機率 vs. 低找回機率）。

---

### 區塊 5：結尾與附錄（1 頁主軸 + 2 頁附錄）

#### Slide 12: Conclusion, Business Value & References
* **實務建議**：
  * **給警方**：夏季（6–9 月）與戶外／公寓熱區加強巡邏與防盜宣導。
  * **給民眾**：高價車務必留存序號與購車證明，失竊後 **6 小時內儘速報案**以大幅提升找回機會。
* **References**：Toronto Police Service Open Data Portal、Scikit-learn、Pandas、Flask、Postman 官方文件。

#### Appendix A1: Dataset Schema & Missing Value Audit *(不上台講，供書面評分檢查)*
* 主要欄位名稱、資料型態與數值範圍簡表（對照 Metadata）。
* 缺失值統計表（`Missing_Count` 與 `Missing_%`，由 `train_and_export_model.py` 輸出）。

#### Appendix A2: Unsupervised Insights — K-Means Clustering *(不上台講，爭取 5% 創意加分)*
* 放 Step 6 的 **多倫多地理熱區分群圖（Geographic Zones）** 與 **車價 × 時段分群圖（Cost / Time Case Types）** 及簡短結論。

---

## 二、 繳交打包檢核清單（Submission Checklist）

* **ZIP 檔名格式**：`Bicycle_theft_Group_5_section_<班級代號>COMP309Project.zip`
* **上傳位置**：`Week 14: Group Project#2` 作業資料夾
* **壓縮檔內必備項目**：
  - [ ] `Group5_CheckPoint2_2.py`（完整 EDA 與 K-Means 分析程式）
  - [ ] `train_and_export_model.py`（Logistic Regression vs. Decision Tree 比較與 `pickle` 匯出程式）
  - [ ] `app_bike.py`（Flask API 與網頁後端）
  - [ ] `bike_best_model.pkl`（序列化後的最佳模型與 Pipeline）
  - [ ] `sample_test_cases.json`（未參與訓練的測試資料範例）
  - [ ] `templates/index.html` 與 `templates/result.html`
  - [ ] 最終定稿 PowerPoint 簡報（`.pptx`）