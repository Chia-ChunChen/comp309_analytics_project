# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Step 2: Correlation Analysis, Basic Decision Tree & Clustering
針對教授問題：What correlation did you find between the stolen bike. Same thing for recovered bike. Why?

@author: Group 5
@author: Po-Kai Chao
@author: Chia Chun Chen
@author: Ruifeng Jin
@author: Huiyu (Diana) Ren
@author: Xinya Tang

【整體分工概念】
這支程式先搭好主要骨架與核心概念，部分細節（例如更多圖表、Pruning 迴圈、Elbow Method、
不平衡資料處理等）刻意保留 # TODO 區塊，讓其他組員接手補上。
寫法盡量比照教授課堂 Exercise 7b、Exercise 8 與 Week 11 Clustering 的基礎語法。
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------------------------------
# 讀取資料集（自動抓取目前資料夾路徑，不用寫死個人電腦路徑）
# ------------------------------------------------------------------
if '__file__' in globals():
    path = os.path.dirname(os.path.abspath(__file__))
else:
    path = os.getcwd()

filename = "Bicycle_Thefts_Open_Data_-8919999175893776292.csv"
fullpath = os.path.join(path, filename)

df = pd.read_csv(fullpath)
print("原始資料維度 (筆數, 欄位數):", df.shape)


#%% 第一步：我們通常會先從「數值線性相關係數 (Pearson Correlation)」開始檢查——但會發現這不是我們要的
"""
【思考邏輯 - 第一步】
1. 聽到教授問 "correlation"，大部分人的第一反應都是直接算 .corr()（皮爾森相關係數）。
2. 在上一個檔案的 Plot 6 熱力圖裡，因為目標欄位 STATUS 是文字（STOLEN / RECOVERED / UNKNOWN），
   所以原本的 .corr() 根本沒有把目標變數算進去，只能用來抓特徵之間的重複欄位（共線性）。
3. 於是我們這裡做第一個實驗：先排除 UNKNOWN，參考教授 Exercise 7b (Bank.csv) 的寫法，
   用 np.where() 把 STATUS 轉成數字（RECOVERED = 1, STOLEN = 0），再算一次 .corr()。
4. 【實驗結果（碰壁了！）】：
   跑出來會發現所有數值欄位與 IS_RECOVERED 的相關係數都超級接近 0（幾乎都在 -0.03 到 +0.01 之間）。
   原因有兩個：
   (a) 類別極度不平衡（STOLEN 約 99% vs. RECOVERED 約 1%），會把線性相關係數壓扁。
   (b) 這份資料最重要的線索（場所類型、車種、罪名）都是「文字類別」，沒辦法直接算線性相關。
5. 【結論】：單靠皮爾森相關係數無法回答教授的問題，因此下一步必須轉換方向！
"""

# 只保留 STOLEN 和 RECOVERED，排除無法判斷的 UNKNOWN
cond_stolen = (df['STATUS'] == 'STOLEN')
cond_recovered = (df['STATUS'] == 'RECOVERED')
df_bin = df[cond_stolen | cond_recovered].copy()

# 參考 Exercise 7b 寫法：把目標欄位轉成 1 (已找回) 和 0 (未找回)
df_bin['IS_RECOVERED'] = np.where(df_bin['STATUS'] == 'RECOVERED', 1, 0)

# 檢查 0 與 1 的筆數分佈
print("\n--- 第一步：目標變數 0/1 筆數統計 ---")
print(df_bin['IS_RECOVERED'].value_counts())

# 挑出純數值欄位，計算跟 IS_RECOVERED 的線性相關係數
numeric_df = df_bin.select_dtypes(include=[np.number])
corr_with_target = numeric_df.corr()['IS_RECOVERED'].sort_values(ascending=False)

print("\n--- 第一步結果：各數值欄位與 IS_RECOVERED 的線性相關係數 ---")
print(corr_with_target)


#%% 第二步：轉換方向往「分組比較 (Groupby) 與 找回比例 (Crosstab)」檢查——真正該查的 3 個切入點
"""
【思考邏輯 - 第二步】
既然整體的 .corr() 看不出東西，我們轉換方向，參考教授 Exercise 7b (Bank.csv) 的分析手法，
把 STOLEN 和 RECOVERED 分成兩組對比，從以下 4 個切入點尋找真正的關聯：

切入點 1（數值特徵分組對比）：
  用 groupby('STATUS') 比較「被找回」與「未找回」在車價 (BIKE_COST)、變速 (BIKE_SPEED)、
  年份 (OCC_YEAR) 的平均值與中位數。
  （註：因為前面 Exploration 發現車價有 $120,000 極端離群值，所以看中位數 Median 比看平均更準！）

切入點 2（類別特徵改看「找回比例 %」，不看總筆數）：
  因為 STOLEN 有四萬筆，如果只看筆數長條圖，幾百筆的 RECOVERED 會被淹沒。
  所以參考 Exercise 7b 的 crosstab，算出每個地點 (PREMISES_TYPE)、車種 (BIKE_TYPE) 的「找回率 (%)」。

切入點 3（檢查假性強關聯 / Data Leakage）：
  檢查主要罪名 (PRIMARY_OFFENCE) 與找回率的關係。會發現像 'PROPERTY - FOUND'（拾獲物品）
  找回率高達將近 70%！這時候要特別提醒教授：這不是「造成找回的原因」，而是「車子已經被找回後
  警察才登記這個罪名」（資料洩漏 Data Leakage），後面訓練模型時必須小心處理或剔除。
  
切入點 4（失竊單車內部規律）
  前面切入點 1～3 都是比較 STOLEN 與 RECOVERED 的差異；這裡單獨取出 STOLEN 資料，
  正面回答教授前半題「失竊單車本身有哪些規律」：
  (4A) 依場所類型 (PREMISES_TYPE) 分組，檢查哪種場所失竊最多、以及各場所被偷單車的
       車價中位數 (BIKE_COST) 與失竊時段中位數 (OCC_HOUR) 是否有關聯
       （例如商業區與公寓多為高價車，校園與捷運站多為白天平價通勤車）。
  (4B) 統計各月份 (OCC_MONTH) 的失竊筆數，檢查失竊案件與季節的關聯（多倫多夏季高峰 vs. 冬季銳減）。
"""

# --- 切入點 1：數值特徵依 STATUS 分組比較中位數 ---
cols_to_check = ['BIKE_COST', 'BIKE_SPEED', 'OCC_HOUR', 'OCC_YEAR']

print("\n--- 切入點 1B：STOLEN vs RECOVERED 中位數 (Median - 較不受離群值干擾) ---")
print(df_bin.groupby('STATUS')[cols_to_check].median())

# --- 切入點 1C：報案時間差 (以小時計算) 是否影響找回率 ---
# 注意：OCC_DATE 與 REPORT_DATE 的時間部分只有 04:00/05:00 (UTC 午夜，不含真實時段)，
# 因此先用 .dt.normalize() 去除時區/夏令時間偏移，再結合 OCC_HOUR 與 REPORT_HOUR 算出精確小時差
occ_dt = pd.to_datetime(df_bin['OCC_DATE'], errors='coerce').dt.normalize()
rep_dt = pd.to_datetime(df_bin['REPORT_DATE'], errors='coerce').dt.normalize()
df_bin['REPORT_DELAY_HOURS'] = (rep_dt - occ_dt).dt.days * 24 + (df_bin['REPORT_HOUR'] - df_bin['OCC_HOUR'])
df_delay_valid = df_bin[df_bin['REPORT_DELAY_HOURS'] >= 0]

print("\n--- 切入點 1C：STOLEN vs RECOVERED 報案延遲小時數 (REPORT_DELAY_HOURS) 中位數與平均 ---")
print(df_delay_valid.groupby('STATUS')['REPORT_DELAY_HOURS'].agg(['count', 'median', 'mean']))


# --- 切入點 2：類別特徵交叉表（算出各類別的「找回率 %」） ---
# 2A. 檢查失竊場所類型 (PREMISES_TYPE)
table_premises = pd.crosstab(df_bin['PREMISES_TYPE'], df_bin['STATUS'])
table_premises['Total'] = table_premises['RECOVERED'] + table_premises['STOLEN']
table_premises['Recovery_Rate_%'] = (table_premises['RECOVERED'] / table_premises['Total']) * 100
table_premises = table_premises.sort_values(by='Recovery_Rate_%', ascending=False)

print("\n--- 切入點 2A：各場所類型 (PREMISES_TYPE) 的找回率 (%) ---")
print(table_premises)

# 2B. 檢查腳踏車車種 (BIKE_TYPE)
table_type = pd.crosstab(df_bin['BIKE_TYPE'], df_bin['STATUS'])
table_type['Total'] = table_type['RECOVERED'] + table_type['STOLEN']
table_type['Recovery_Rate_%'] = (table_type['RECOVERED'] / table_type['Total']) * 100
# 只看案件總數 >= 50 的車種，避免樣本太少造成比例失真
table_type_filtered = table_type[table_type['Total'] >= 50]
table_type_filtered = table_type_filtered.sort_values(by='Recovery_Rate_%', ascending=False)

print("\n--- 切入點 2B：主要車種 (BIKE_TYPE, 案件>=50) 的找回率 (%) ---")
print(table_type_filtered.head(10))

# 2C. 檢查警局分區 (DIVISION)
table_division = pd.crosstab(df_bin['DIVISION'], df_bin['STATUS'])
table_division['Total'] = table_division['RECOVERED'] + table_division['STOLEN']
table_division['Recovery_Rate_%'] = (table_division['RECOVERED'] / table_division['Total']) * 100
table_division = table_division.sort_values(by='Recovery_Rate_%', ascending=False)

print("\n--- 切入點 2C：各警局分區 (DIVISION) 的找回率 (%) ---")
print(table_division)


# --- 切入點 3：檢查 PRIMARY_OFFENCE 是否有資料洩漏 (Data Leakage) ---
table_offence = pd.crosstab(df_bin['PRIMARY_OFFENCE'], df_bin['STATUS'])
table_offence['Total'] = table_offence['RECOVERED'] + table_offence['STOLEN']
table_offence['Recovery_Rate_%'] = (table_offence['RECOVERED'] / table_offence['Total']) * 100
table_offence_filtered = table_offence[table_offence['Total'] >= 50]
table_offence_filtered = table_offence_filtered.sort_values(by='Recovery_Rate_%', ascending=False)

print("\n--- 切入點 3：主要罪名 (PRIMARY_OFFENCE) 找回率（檢查 Data Leakage） ---")
print(table_offence_filtered.head(6))


# --- 切入點 3B：發現 Data Leakage 後，把「找回後才登記的罪名」整列移除，並做前後對比 ---
"""
【思考邏輯 - 切入點 3B】
1. 只在模型裡拿掉 PRIMARY_OFFENCE 欄位還不夠！這些列本身的 OCC_DATE、PREMISES_TYPE、經緯度
   記錄的是「車子被找到 / 被查獲的時間與地點」，而不是失竊當下的資訊。
   例如 PROPERTY - FOUND 大多登記在 Outside（車子在街上被撿到），而且常常 OCC_DATE = REPORT_DATE。
2. 所以我們把以下「車子找回 / 查獲後才會登記」的罪名整列移除：
   PROPERTY - FOUND、PROPERTY - RECOVERED、POSSESSION PROPERTY OBC UNDER/OVER（持有贓物）、
   TRAFFICKING PROPERTY OBC UNDER（販賣贓物）。
3. FTC（Fail To Comply，違反緩刑 / 保釋條件）類罪名先保留：它是嫌犯違規的紀錄，
   不能直接判斷是車子找回後才補登，暫時不當作洩漏處理。
4. 移除前先複製一份 df_bin_raw，下面印出「移除前 vs 移除後」的對比，確認哪些結論會被洩漏影響。
   之後的切入點 4、第三步圖表、第五步 Decision Tree、第六步 K-Means 全部改用移除後的 df_bin。
"""
leak_offences = ['PROPERTY - FOUND', 'PROPERTY - RECOVERED',
                 'POSSESSION PROPERTY OBC UNDER', 'POSSESSION PROPERTY OBC OVER',
                 'TRAFFICKING PROPERTY OBC UNDER']

df_bin_raw = df_bin.copy()  # 保留移除前的資料，用來做前後對比
leak_cond = df_bin['PRIMARY_OFFENCE'].isin(leak_offences)

print("\n--- 切入點 3B：被移除的 Data Leakage 列數（依 STATUS） ---")
print(df_bin[leak_cond]['STATUS'].value_counts())

df_bin = df_bin[~leak_cond].copy()
print("移除前筆數:", len(df_bin_raw), " 移除後筆數:", len(df_bin))

# 前後對比 1：各場所類型 (PREMISES_TYPE) 找回率
table_premises_clean = pd.crosstab(df_bin['PREMISES_TYPE'], df_bin['STATUS'])
table_premises_clean['Total'] = table_premises_clean['RECOVERED'] + table_premises_clean['STOLEN']
table_premises_clean['Recovery_Rate_%'] = (table_premises_clean['RECOVERED'] / table_premises_clean['Total']) * 100

premises_compare = pd.DataFrame({
    'Before_Rate_%': table_premises['Recovery_Rate_%'],
    'After_Rate_%': table_premises_clean['Recovery_Rate_%']
}).sort_values(by='After_Rate_%', ascending=False)
print("\n--- 前後對比 1：各場所類型找回率 (%)，移除前 vs 移除後 ---")
print(premises_compare)

# 前後對比 2：車價中位數 (BIKE_COST)
cost_compare = pd.DataFrame({
    'Before_Median_Cost': df_bin_raw.groupby('STATUS')['BIKE_COST'].median(),
    'After_Median_Cost': df_bin.groupby('STATUS')['BIKE_COST'].median()
})
print("\n--- 前後對比 2：STOLEN vs RECOVERED 車價中位數，移除前 vs 移除後 ---")
print(cost_compare)

# 前後對比 3：報案延遲小時數（中位數與平均數），移除前 vs 移除後
df_delay_clean = df_bin[df_bin['REPORT_DELAY_HOURS'] >= 0]
delay_compare = pd.DataFrame({
    'Before_Median_Hrs': df_delay_valid.groupby('STATUS')['REPORT_DELAY_HOURS'].median(),
    'After_Median_Hrs': df_delay_clean.groupby('STATUS')['REPORT_DELAY_HOURS'].median(),
    'Before_Mean_Hrs': df_delay_valid.groupby('STATUS')['REPORT_DELAY_HOURS'].mean(),
    'After_Mean_Hrs': df_delay_clean.groupby('STATUS')['REPORT_DELAY_HOURS'].mean()
})
print("\n--- 前後對比 3：報案延遲小時數，移除前 vs 移除後 ---")
print(delay_compare.to_string())


# --- 切入點 4：回答教授前半題——只看「失竊單車 (STOLEN)」內部的特徵關聯 ---
# 前面切入點 1~3 是比較 STOLEN vs RECOVERED 的差異；這裡補上 STOLEN 本身內部的關聯
df_stolen = df_bin[df_bin['STATUS'] == 'STOLEN']

print("\n--- 切入點 4A：失竊單車內部——不同場所 (PREMISES_TYPE) 的筆數、車價中位數與失竊時段中位數 ---")
stolen_by_premises = df_stolen.groupby('PREMISES_TYPE').agg(
    Count=('STATUS', 'count'),
    Median_Cost=('BIKE_COST', 'median'),
    Median_Hour=('OCC_HOUR', 'median')
).sort_values(by='Count', ascending=False)
print(stolen_by_premises)

print("\n--- 切入點 4B：失竊單車內部——各月份 (OCC_MONTH) 失竊筆數（檢查季節性） ---")
print(df_stolen['OCC_MONTH'].value_counts())


#%% 第三步：拿出「視覺化證據 (Evidence)」支撐我們的說法
"""
【思考邏輯 - 第三步】
口頭跟教授說「貴的車比較容易找回」或「戶外比公寓容易找回」沒有說服力，
必須拿出直接對應第二步的圖表當作證據（以下圖表都使用切入點 3B 移除洩漏列之後的資料）：
1. 證據圖 1（數值證據）：並排盒鬚圖 (Boxplot)，對比 STOLEN 和 RECOVERED 的車價中位數差異
   （加上 showfliers=False 隱藏極端值，讓箱子清楚對比）。移除洩漏列後，RECOVERED 中位數
   從 $850 降到 $800，但仍高於 STOLEN 的 $700，代表「車價較高較容易找回」的關聯還在。
2. 證據圖 2（類別證據 + 前後對比）：把各場所「找回率 (%)」的移除前 / 移除後畫成並排長條圖。
   移除前 Outside (戶外) 找回率最高 (1.36%)，看起來將近 Apartment (公寓, 0.74%) 的兩倍；
   但移除洩漏列後 Outside 掉到 0.88%，變成 House (獨棟, 1.03%) 最高，Apartment 最低之一 (0.68%)。
   → 證明原本「戶外最容易找回」大部分是 Data Leakage 造成的假象（被撿到的車都登記在戶外）。
"""

# 證據圖 1：STOLEN vs RECOVERED 的車價對比盒鬚圖（移除洩漏列後）
plt.figure(figsize=(7, 5))
sns.boxplot(data=df_bin, x='STATUS', y='BIKE_COST', showfliers=False)
plt.title('Evidence 1: Bike Cost Comparison (Stolen vs Recovered, Leakage Removed)')
plt.xlabel('Status')
plt.ylabel('Bike Cost ($)')
plt.show()

# 證據圖 2：不同場所類型的「找回率 (%)」移除前 vs 移除後 並排長條圖
premises_compare.plot(kind='bar', figsize=(9, 4), color=['lightgray', 'teal'])
plt.title('Evidence 2: Recovery Rate (%) by Premises Type (Before vs After Leakage Removal)')
plt.xlabel('Premises Type')
plt.ylabel('Recovery Rate (%)')
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# TODO (留給組員補上): 參考 Exercise 7b 的 table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
# 補畫 BIKE_TYPE 或 DIVISION 的找回率圖表當作額外證據。


#%% 第四步：回答教授最後的靈魂拷問——「Why？」（分析結論筆記）
"""
【思考邏輯 - 第四步：為什麼會出現這些關聯？(Why?)】
數據只告訴我們「發生了什麼 (What)」，以下整理回答教授 "Why?" 的核心推論：

1. 為什麼所有數值的線性相關係數都接近 0？（整體找回率 < 1%）
   - 現實原因：腳踏車體積小、多數車主沒有向警方登記車身序號 (Serial Number)，
     被偷後很快就被拆解或轉手，所以單靠任何單一欄位都很難直接決定找不找得回來。
   - 專案意義：這正好證明我們需要用多特徵的「機器學習模型」並處理「類別不平衡」。

2. 為什麼已找回 (RECOVERED) 的車，中位數價格比未找回 ($700) 高？
   （移除洩漏列前 $850，移除後 $800，差距縮小但仍存在，所以這個關聯是真的）
   - 現實原因：高價車、公路車 (RC) 或特殊車種 (BM) 的車主，通常更重視自己的愛車，
     比較容易保留購買證明與序號、更積極報警並在二手平台追蹤；且特殊車種辨識度高，
     警方查獲贓物時較容易比對出失主。

3. 為什麼原本看起來「戶外 (Outside) 找回率最高」，移除洩漏列後卻變成獨棟住宅 (House) 最高？
   - 數據原因（先檢討自己）：移除前 Outside 1.36% 最高，但其中很多 RECOVERED 是
     PROPERTY - FOUND 這類「車子在街上被撿到才登記」的案件，PREMISES_TYPE 記錄的是撿到的地點，
     不是失竊地點。移除後 Outside 掉到 0.88%，House 1.03% 變第一，Apartment 只有 0.68%。
   - 現實原因（推論）：獨棟住宅失竊多半是自家車庫 / 前院，車主很快發現並報案，也比較會保留
     購買證明與序號；公寓地下室或儲藏室常是集團有計畫下手，車輛容易直接被整批運走銷贓，
     所以 House 約為 Apartment 的 1.5 倍。

4. 為什麼年份較早的案件 (OCC_YEAR 較小) 找回比例略高？
   - 現實原因：時間經過越久，失竊車在後續警方路檢或破獲贓車集團時被找回的累積機會越高。
   
5. （對應 1C 與 3B）：為什麼越快報案的車較容易找回？
   - 數據確認：移除洩漏列前，RECOVERED 報案延遲中位數 8 小時、平均 105.1 小時；因為 PROPERTY - FOUND
     常常 OCC_DATE = REPORT_DATE 且同小時登記，會把延遲拉低。移除後中位數升到 13 小時、平均升到 123.8 小時，
     但仍明顯快於 STOLEN（中位數 23 小時、平均 236.0 小時），所以「越快報案越容易找回」的關聯在清理後依然成立。
   - 現實原因：腳踏車體積小、拆解轉手極快，黃金時間內報案能讓警方在巡邏或查獲現場即時比對失主。

6. （對應切入點 4）：為什麼夏季（6–9 月）失竊量暴增、且不同場所車價不同？多倫多冬季嚴寒降雪導致騎車人數銳減；商業區與公寓住戶多停放中高階單車，而校園與捷運站周邊多為學生與通勤族的平價代步車。
"""


#%% 第五步（延伸示範 A）：Decision Tree 基礎概念（參考教授 Exercise 8 範例）
"""
【為什麼在這裡加入 Decision Tree？】
1. 這是作業規定的必用分類模型之一。
2. 決策樹的 .feature_importances_（特徵重要性）可以幫我們從「非線性」的角度，
   再次驗證到底是哪些特徵對判斷 STOLEN / RECOVERED 最重要！
3. 這裡先用最基礎的寫法跑通概念（只挑幾個基本欄位、先做簡單補值與 Dummy 轉換），
   進階的資料清理、類別不平衡處理 (SMOTE / class_weight) 與 Pruning 迴圈留給組員擴充。
"""

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
from sklearn import metrics

# 1. 先挑幾個核心特徵當作基礎示範（故意先不放 PRIMARY_OFFENCE 避免 Data Leakage）
selected_features = ['BIKE_COST', 'BIKE_SPEED', 'OCC_HOUR', 'OCC_YEAR', 'PREMISES_TYPE', 'BIKE_TYPE']
dt_data = df_bin[selected_features + ['IS_RECOVERED']].copy()

# 2. 非常基礎的缺失值處理（參考 Exercise 6：數值補中位數，文字補 'Unknown'）
dt_data['BIKE_COST'] = dt_data['BIKE_COST'].fillna(dt_data['BIKE_COST'].median())
dt_data['BIKE_SPEED'] = dt_data['BIKE_SPEED'].fillna(dt_data['BIKE_SPEED'].median())
dt_data['PREMISES_TYPE'] = dt_data['PREMISES_TYPE'].fillna('Unknown')
dt_data['BIKE_TYPE'] = dt_data['BIKE_TYPE'].fillna('Unknown')

# 3. 切分特徵 X 與目標 Y
X = dt_data[selected_features]
Y = dt_data['IS_RECOVERED']

# 4. 參考教授 Decision Tree.py 範例：把文字特徵轉成 0/1 數字 (Dummy Variables)
X = pd.get_dummies(X, drop_first=True)

# 5. 參考 Exercise 8：80% 訓練集、20% 測試集（加上 stratify=Y 確保 99:1 類別比例一致）
trainX, testX, trainY, testY = train_test_split(X, Y, test_size=0.2, random_state=99, stratify=Y)

# 6. 參考 Exercise 8：建立基礎決策樹（加上 class_weight='balanced' 稍微對抗 99:1 不平衡）
dt_basic = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=3,
    min_samples_split=20,
    class_weight='balanced',
    random_state=99
)
dt_basic.fit(trainX, trainY)

# 7. 簡單檢查準確率、混淆矩陣與特徵重要性（Exercise 8 練習 2 的概念）
# 注意：在 99:1 不平衡資料加上 class_weight='balanced' 後，單看 Accuracy 會變低，
# 必須搭配 Confusion Matrix 才能看出模型是否真的開始抓到 RECOVERED 案件
testY_predict = dt_basic.predict(testX)
print("\n--- 第五步：基礎 Decision Tree 測試集準確率與混淆矩陣 ---")
print("Accuracy:", metrics.accuracy_score(testY, testY_predict))
print("Confusion Matrix (列=實際 [STOLEN, RECOVERED], 欄=預測 [STOLEN, RECOVERED]):")
print(metrics.confusion_matrix(testY, testY_predict))

# 用基本迴圈印出前幾名重要特徵（不寫複雜語法糖）
importances = pd.Series(dt_basic.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=False)
print("\n--- Decision Tree 特徵重要性排行 (Top 8) ---")
print(importances.head(8))

# 8. 參考教授 Decision Tree.py 範例：畫出淺層決策樹結構（max_depth=3 看得最清楚）
plt.figure(figsize=(14, 6))
plot_tree(dt_basic, feature_names=list(X.columns), class_names=['STOLEN', 'RECOVERED'], filled=True, fontsize=8)
plt.title('Basic Decision Tree (max_depth=3, Balanced Weight)')
plt.show()

# TODO (留給負責 Decision Tree 的組員補上):
# Decision Tree Optimization
# Completed by Xinya Tang
# 1. 補上 Exercise 8 的 for 迴圈測試 max_depth = 1 到 10 (Pruning) 並紀錄表格。
#%% Step 5.1: Decision Tree Pruning

pruning_results = []

for depth in range(1, 11):

    dt_pruned = DecisionTreeClassifier(
        criterion='entropy',
        max_depth=depth,
        min_samples_split=20,
        class_weight='balanced',
        random_state=99
    )

    dt_pruned.fit(trainX, trainY)

    train_predict = dt_pruned.predict(trainX)

    accuracy = metrics.accuracy_score(
        trainY, train_predict
    )

    recall = metrics.recall_score(
        trainY, train_predict
    )

    precision = metrics.precision_score(
        trainY, train_predict,
        zero_division=0
    )

    f1 = metrics.f1_score(
        trainY, train_predict,
        zero_division=0
    )

    pruning_results.append([
        depth, accuracy, recall, precision, f1
    ])

pruning_table = pd.DataFrame(
    pruning_results,
    columns=[
        'Max Depth',
        'Train Accuracy',
        'Train Recall',
        'Train Precision',
        'Train F1 Score'
    ]
)

print("\n--- Step 5.1: Decision Tree Pruning ---")
print(pruning_table)

# 2. 補上 10-Fold Cross Validation (KFold + cross_val_score)。

#%% Step 5.2: 10-Fold Cross Validation

from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_val_score

crossvalidation = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=99
)

cv_results = []

for depth in range(1, 11):

    dt_cv = DecisionTreeClassifier(
        criterion='entropy',
        max_depth=depth,
        min_samples_split=20,
        class_weight='balanced',
        random_state=99
    )

    accuracy = np.mean(cross_val_score(
        dt_cv, trainX, trainY,
        scoring='accuracy',
        cv=crossvalidation,
        n_jobs=1
    ))

    recall = np.mean(cross_val_score(
        dt_cv, trainX, trainY,
        scoring='recall',
        cv=crossvalidation,
        n_jobs=1
    ))

    precision = np.mean(cross_val_score(
        dt_cv, trainX, trainY,
        scoring='precision',
        cv=crossvalidation,
        n_jobs=1
    ))

    f1 = np.mean(cross_val_score(
        dt_cv, trainX, trainY,
        scoring='f1',
        cv=crossvalidation,
        n_jobs=1
    ))

    cv_results.append([
        depth, accuracy, recall, precision, f1
    ])

cv_table = pd.DataFrame(
    cv_results,
    columns=[
        'Max Depth',
        'CV Accuracy',
        'CV Recall',
        'CV Precision',
        'CV F1 Score'
    ]
)

print("\n--- Step 5.2: 10-Fold Cross Validation ---")
print(cv_table)

# Training vs Cross Validation F1 Score

plt.figure(figsize=(9, 5))

plt.plot(
    pruning_table['Max Depth'],
    pruning_table['Train F1 Score'],
    marker='o',
    label='Training F1 Score'
)

plt.plot(
    cv_table['Max Depth'],
    cv_table['CV F1 Score'],
    marker='s',
    label='Cross Validation F1 Score'
)

plt.axvline(
    x=2,
    color='gray',
    linestyle='--',
    label='Selected Depth = 2'
)

plt.xlabel('Max Depth')
plt.ylabel('F1 Score')
plt.title('Decision Tree: Training vs Cross Validation')
plt.xticks(range(1, 11))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
# 3. 補上 Confusion Matrix 熱力圖與 ROC Curve（作業評分必備！）。

#%% Step 5.3: Optimized Decision Tree Evaluation

best_depth = int(
    cv_table.loc[
        cv_table['CV F1 Score'].idxmax(),
        'Max Depth'
    ]
)

dt_optimized = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=best_depth,
    min_samples_split=20,
    class_weight='balanced',
    random_state=99
)

dt_optimized.fit(trainX, trainY)

test_predict = dt_optimized.predict(testX)

test_probability = dt_optimized.predict_proba(testX)[:, 1]

print("\n--- Step 5.3: Optimized Decision Tree ---")
print("Best Max Depth:", best_depth)

print("Accuracy:",
      metrics.accuracy_score(testY, test_predict))

print("Recall:",
      metrics.recall_score(testY, test_predict))

print("Precision:",
      metrics.precision_score(testY, test_predict,
                              zero_division=0))

print("F1 Score:",
      metrics.f1_score(testY, test_predict,
                       zero_division=0))

print("ROC AUC:",
      metrics.roc_auc_score(testY, test_probability))

# Confusion Matrix Heatmap

cm_optimized = metrics.confusion_matrix(
    testY, test_predict
)

print("\nOptimized Confusion Matrix:")
print(cm_optimized)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm_optimized,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['STOLEN', 'RECOVERED'],
    yticklabels=['STOLEN', 'RECOVERED']
)

plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Optimized Decision Tree Confusion Matrix')
plt.tight_layout()
plt.show()

# ROC Curve

fpr, tpr, thresholds = metrics.roc_curve(
    testY, test_probability
)

roc_auc = metrics.auc(fpr, tpr)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr, tpr,
    label='Decision Tree (AUC = %.4f)' % roc_auc
)

plt.plot(
    [0, 1], [0, 1],
    linestyle='--',
    color='gray',
    label='Random Classifier'
)

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Optimized Decision Tree ROC Curve')
plt.legend()
plt.tight_layout()
plt.show()
# 4. 嘗試把 1C 算出的 REPORT_DELAY_HOURS 加入特徵，測試是否能提升 Recall / Precision
#%% Step 5.4: Feature Optimization

# Add REPORT_DELAY_HOURS to the existing features

trainX_new = trainX.copy()
testX_new = testX.copy()

report_delay = df_bin['REPORT_DELAY_HOURS'].copy()

# Replace invalid negative values with NaN
report_delay = report_delay.where(report_delay >= 0)

# Add the new feature using the original row indexes
trainX_new['REPORT_DELAY_HOURS'] = report_delay.loc[
    trainX.index
]

testX_new['REPORT_DELAY_HOURS'] = report_delay.loc[
    testX.index
]

print("\n--- Step 5.4: Feature Optimization ---")
print("Original Training Shape:", trainX.shape)
print("New Training Shape:", trainX_new.shape)
print("Original Testing Shape:", testX.shape)
print("New Testing Shape:", testX_new.shape)


from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

dt_new = make_pipeline(
    SimpleImputer(strategy='median'),

    DecisionTreeClassifier(
        criterion='entropy',
        max_depth=best_depth,
        min_samples_split=20,
        class_weight='balanced',
        random_state=99
    )
)

new_cv_results = []

for score in ['accuracy', 'recall', 'precision', 'f1']:

    cv_score = np.mean(cross_val_score(
        dt_new,
        trainX_new,
        trainY,
        scoring=score,
        cv=crossvalidation,
        n_jobs=1
    ))

    new_cv_results.append(cv_score)

original_cv = cv_table[
    cv_table['Max Depth'] == best_depth
].iloc[0]

feature_comparison = pd.DataFrame({
    'Metric': ['Accuracy', 'Recall', 'Precision', 'F1 Score'],

    'Original Features': [
        original_cv['CV Accuracy'],
        original_cv['CV Recall'],
        original_cv['CV Precision'],
        original_cv['CV F1 Score']
    ],

    'With Report Delay': new_cv_results
})

print("\n--- Feature Comparison (Cross Validation) ---")
print(feature_comparison)

# Feature Comparison Bar Chart

feature_comparison.set_index('Metric').plot(
    kind='bar',
    figsize=(9, 5),
    color=['steelblue', 'teal']
)

plt.title('Decision Tree: Before vs After Feature Optimization')
plt.ylabel('Cross Validation Score')
plt.xlabel('Evaluation Metrics')
plt.xticks(rotation=0)
plt.legend()
plt.tight_layout()
plt.show()

#%% 第六步（延伸示範 B）：Clustering (K-Means) 基礎概念（參考 Week 11 Wine 範例）
"""
【為什麼在這裡加入 Clustering (K-Means)？】
1. 重要觀念：Clustering 是「非監督式學習」，不能直接拿來預測 STOLEN / RECOVERED，
   但作業第一頁寫說這個系統要「協助多倫多警方針對特定區域加強防盜」。
2. 所以我們拿「經緯度座標 (LONG_WGS84, LAT_WGS84)」來跑 K-Means，把多倫多的失竊地點
   依地理距離粗略分成 4 個「地理區域 (Geographic Zones)」（註：K-Means 是依距離切分區域，
   不是密度熱點偵測，這裡主要是檢查不同地理區塊的案件量與找回率是否有差異），
   這可以當作專案的創意加分亮點 (5%)，甚至可以把分出來的區域編號當成新特徵加回分類模型！
3. 以下完全比照 Week 11 Clustering Exercise 的寫法：先做 Min-Max 正規化，再跑 KMeans。
"""

from sklearn.cluster import KMeans

# 1. 取出經緯度欄位，並濾掉前面 Exploration 發現的異常 (0, 0) 座標
geo_cond = (df_bin['LAT_WGS84'] > 40) & (df_bin['LONG_WGS84'] < -70)
df_geo = df_bin[geo_cond][['LONG_WGS84', 'LAT_WGS84', 'STATUS', 'IS_RECOVERED']].copy()

# 重新整理索引編號（避免等等貼上分群標籤時對不齊）
df_geo = df_geo.reset_index(drop=True)

# 2. 參考 Week 11 Wine 範例：套用 Min-Max Normalization 公式將座標縮放到 0~1 之間
geo_coords = df_geo[['LONG_WGS84', 'LAT_WGS84']]
geo_norm = (geo_coords - geo_coords.min()) / (geo_coords.max() - geo_coords.min())

# 3. 參考 Week 11 Wine 範例：建立基礎 K-Means 模型（這裡先示範分成 4 個地理區域 K=4）
model_km = KMeans(n_clusters=4, random_state=42, n_init=10)
model_km.fit(geo_norm)

# 4. 把分群結果貼回資料表，印出 J-score (inertia_)
df_geo['clust'] = pd.Series(model_km.labels_)
print("\n--- 第六步：K-Means (K=4) 地理區域分群結果 ---")
print("K=4 J-score (Inertia):", model_km.inertia_)
print("\n各地理區域的失竊筆數：")
print(df_geo['clust'].value_counts().sort_index())

# 順便檢查一下每個地理區域的「找回率 (%)」，呼應教授的關聯問題！
cluster_rec_rate = df_geo.groupby('clust')['IS_RECOVERED'].mean() * 100
print("\n各地理區域的腳踏車找回率 (%)：")
print(cluster_rec_rate)

# 5. 參考 Week 11 散佈圖寫法：畫出多倫多腳踏車失竊地理區域分佈圖（像地圖一樣）
plt.figure(figsize=(8, 6))
plt.scatter(df_geo['LONG_WGS84'], df_geo['LAT_WGS84'], c=df_geo['clust'], cmap='viridis', s=5, alpha=0.5)
plt.title('Toronto Bike Theft Geographic Zones (K-Means, K=4)')
plt.xlabel('Longitude (LONG_WGS84)')
plt.ylabel('Latitude (LAT_WGS84)')
plt.colorbar(label='Geographic Zone')
plt.show()

# TODO (留給負責 Clustering 的組員補上):
# 1. 補上 Week 11 課堂要求的 Elbow Method（for k in range(1, 11) 畫 Inertia 折線圖找最佳 K 值）。
# 2. 補上 Silhouette Score 驗證最佳分群數（註：4 萬筆算 Silhouette 較慢，可先抽樣例如 sample(5000) 計算）。
# 3. 嘗試把這組分群結果延伸成「高價/平價 vs 失竊時間」的案件分群。
