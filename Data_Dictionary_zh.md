# 自行車失竊開放資料 — 欄位字典

本文件說明多倫多警察局（Toronto Police Service）資料集 `Bicycle_Thefts_Open_Data_-8919999175893776292.csv` 中的全部 **35 個原始欄位**，以及在 `Group5_CheckPoint2.py` 中建立的 **3 個衍生欄位**。

---

## 1. 紀錄識別碼

| 欄位名稱 | 資料型態 | 說明 |
| :---- | :---- | :---- |
| `OBJECTID` | `int64` | 資料庫中自動遞增的唯一列識別碼。 |
| `EVENT_UNIQUE_ID` | `object` | 警方指派給該起失竊事件的唯一案件編號（例如：`GO-20141261431`）。 |

---

## 2. 發生日期與時間（失竊發生的時間）

| 欄位名稱 | 資料型態 | 說明 |
| :---- | :---- | :---- |
| `OCC_DATE` | `object` | 失竊發生的完整日期與時間戳記。 |
| `OCC_YEAR` | `int64` | 失竊發生的年份。 |
| `OCC_MONTH` | `object` | 失竊發生的月份名稱（例如：`January`、`July`）。 |
| `OCC_DOW` | `object` | 失竊發生的星期名稱（例如：`Wednesday`）。 |
| `OCC_DAY` | `int64` | 失竊發生的當月日期（`1`–`31`）。 |
| `OCC_DOY` | `int64` | 失竊發生的當年日序（`1`–`366`）。 |
| `OCC_HOUR` | `int64` | 失竊發生的小時（`0`–`23`）。 |

---

## 3. 報案日期與時間（向警方報案的時間）

| 欄位名稱 | 資料型態 | 說明 |
| :---- | :---- | :---- |
| `REPORT_DATE` | `object` | 案件報案的完整日期與時間戳記。 |
| `REPORT_YEAR` | `int64` | 案件報案的年份。 |
| `REPORT_MONTH` | `object` | 案件報案的月份名稱。 |
| `REPORT_DOW` | `object` | 案件報案的星期名稱。 |
| `REPORT_DAY` | `int64` | 案件報案的當月日期（`1`–`31`）。 |
| `REPORT_DOY` | `int64` | 案件報案的當年日序（`1`–`366`）。 |
| `REPORT_HOUR` | `int64` | 案件報案的小時（`0`–`23`）。 |

---

## 4. 地點與警區管轄範圍

| 欄位名稱 | 資料型態 | 說明 |
| :---- | :---- | :---- |
| `DIVISION` | `object` | 負責該區域的多倫多警察局分局代碼（例如：`D14`、`D52`）。 |
| `LOCATION_TYPE` | `object` | 地點的詳細說明（例如：`Apartment (Rooming House, Condo)`）。 |
| `PREMISES_TYPE` | `object` | 場所的大致類別（例如：`Outside`、`Apartment`、`House`、`Commercial`、`Transit`、`Educational`、`Other`）。 |
| `HOOD_158` | `object` | 依據多倫多新版 **158 個社區（neighbourhood）**邊界系統劃分的社區編號。 |
| `NEIGHBOURHOOD_158` | `object` | 158 社區系統下的社區名稱與編號（例如：`South Parkdale (85)`）。 |
| `HOOD_140` | `object` | 依據多倫多舊版 **140 個社區**邊界系統劃分的社區編號。 |
| `NEIGHBOURHOOD_140` | `object` | 140 社區系統下的社區名稱與編號。 |

---

## 5. 自行車屬性

| 欄位名稱 | 資料型態 | 說明 |
| :---- | :---- | :---- |
| `BIKE_MAKE` | `object` | 自行車的製造商或品牌（例如：`TREK`、`SUPERCYCLE`）。 |
| `BIKE_MODEL` | `object` | 自行車的具體型號名稱（缺失率高，約 40%）。 |
| `BIKE_TYPE` | `object` | 自行車類型的簡碼（例如：`MT` = 登山車、`RG` = 一般車、`RC` = 公路車／競速車、`BM` = BMX、`EL` = 電動自行車、`OT` = 其他）。 |
| `BIKE_SPEED` | `float64` | 自行車的變速段數。 |
| `BIKE_COLOUR` | `object` | 自行車的顏色代碼（例如：`BLK` = 黑色）。 |
| `BIKE_COST` | `float64` | 申報的自行車金額價值，單位為加幣（$）。 |

---

## 6. 案件狀態與罪名（目標變數與資料洩漏檢查）

| 欄位名稱 | 資料型態 | 說明 |
| :---- | :---- | :---- |
| `STATUS` | `object` | **目標變數（Target variable）。** 自行車目前的狀態：`STOLEN`（失竊）、`RECOVERED`（已尋回）或 `UNKNOWN`（未知）。 |
| `PRIMARY_OFFENCE` | `object` | 警方紀錄的主要刑事罪名（例如：`THEFT UNDER`、`B&E`、`PROPERTY - FOUND`）。*註：部分值會導致資料洩漏（Data Leakage）。* |

---

## 7. 地理座標

| 欄位名稱 | 資料型態 | 說明 |
| :---- | :---- | :---- |
| `LONG_WGS84` | `float64` | WGS84 座標系統的經度（單位：度）。 |
| `LAT_WGS84` | `float64` | WGS84 座標系統的緯度（單位：度）。 |
| `x` | `float64` | 投影 X 座標（Web Mercator，與 `LONG_WGS84` 直接冗餘）。 |
| `y` | `float64` | 投影 Y 座標（Web Mercator，與 `LAT_WGS84` 直接冗餘）。 |

---

## 8. 在 `Group5_CheckPoint2.py` 中建立的衍生欄位

| 欄位名稱 | 資料型態 | 說明 |
| :---- | :---- | :---- |
| `IS_RECOVERED` | `int` | `STATUS` 的二元版本（`1` = `RECOVERED`，`0` = `STOLEN`；排除 `UNKNOWN`）。 |
| `REPORT_DELAY_HOURS` | `int` | 失竊發生與報案之間的小時數差（將 `REPORT_DATE - OCC_DATE` 正規化後結合 `REPORT_HOUR - OCC_HOUR` 計算）。 |
| `clust` | `int` | 步驟 6 中由 K-Means 分群模型指派的地理區域標籤（`0`–`3`）。 |
