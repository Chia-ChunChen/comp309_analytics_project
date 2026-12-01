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

# Evidence 1: Bike Cost Comparison Before and After Leakage Removal

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

sns.boxplot(
    data=df_bin_raw,
    x='STATUS',
    y='BIKE_COST',
    showfliers=False,
    ax=axes[0]
)
axes[0].set_title('Before Leakage Removal')
axes[0].set_xlabel('Status')
axes[0].set_ylabel('Bike Cost ($)')

sns.boxplot(
    data=df_bin,
    x='STATUS',
    y='BIKE_COST',
    showfliers=False,
    ax=axes[1]
)
axes[1].set_title('After Leakage Removal')
axes[1].set_xlabel('Status')
axes[1].set_ylabel('Bike Cost ($)')

plt.suptitle('Evidence 1: Bike Cost Comparison')
plt.tight_layout()
plt.show()

# 證據圖 2：不同場所類型的「找回率 (%)」移除前 vs 移除後 並排長條圖
premises_compare.plot(kind='bar', figsize=(9, 4), color=['lightgray', 'teal'])
plt.title('Evidence 2: Recovery Rate (%) by Premises Type (Before vs After Leakage Removal)')
plt.xlabel('Premises Type')
plt.ylabel('Recovery Rate (%)')
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# Evidence 3: Recovery Rate by Bike Type (After Leakage Removal)

# 1. 建立 BIKE_TYPE 與 STATUS 的交叉表
table_bike_type = pd.crosstab(
    df_bin['BIKE_TYPE'].fillna('Unknown'),
    df_bin['STATUS']
)

# 2. 確保 STOLEN 和 RECOVERED 兩個欄位都存在
for status in ['STOLEN', 'RECOVERED']:
    if status not in table_bike_type.columns:
        table_bike_type[status] = 0

table_bike_type = table_bike_type[['STOLEN', 'RECOVERED']]

# 只看案件總數 >= 50 的車種，避免樣本太少造成比例失真
table_bike_type = table_bike_type[table_bike_type.sum(axis=1) >= 50]

# 3. 計算每種車型內部的比例
# 每一列加總為 100%，RECOVERED 部分代表該車型的找回率
bike_type_rate = table_bike_type.div(
    table_bike_type.sum(axis=1).astype(float),
    axis=0
) * 100

# 4. 依照找回率由高到低排序
bike_type_rate = bike_type_rate.sort_values(
    by='RECOVERED',
    ascending=False
)

# 5. 繪製 100% Stacked Bar Chart
bike_type_rate.plot(
    kind='bar',
    stacked=True,
    figsize=(10, 5),
    color=['lightgray', 'teal']
)

plt.title('Evidence 3: Recovery Rate by Bike Type (After Leakage Removal)')
plt.xlabel('Bike Type')
plt.ylabel('Percentage (%)')
plt.ylim(0, 100)
plt.xticks(rotation=45)
plt.legend(title='Status')
plt.tight_layout()
plt.show()

# 6. 印出各車型的實際案件數與找回率，方便解讀圖表
bike_type_summary = table_bike_type.copy()
bike_type_summary['Total'] = bike_type_summary.sum(axis=1)
bike_type_summary['Recovery_Rate_%'] = (
    bike_type_summary['RECOVERED'] /
    bike_type_summary['Total'] * 100
)

print("\n--- Evidence 3: Recovery Rate by Bike Type ---")
print(
    bike_type_summary.sort_values(
        by='Recovery_Rate_%',
        ascending=False
    )
)

#%% Step 4: Analysis and Interpretation (Why?)
"""
1. Weak Linear Correlation

The Pearson correlation coefficients between individual numerical
features and IS_RECOVERED are close to zero. This indicates weak
linear relationships between these features and bicycle recovery.

After removing potential data leakage records, only 322 out of
40,610 bicycles were recovered, giving a recovery rate of 0.79%.

The dataset is highly imbalanced. Multiple features and nonlinear
relationships should be considered when building predictive models.


2. Bike Cost and Recovery

Before leakage removal, the median cost of recovered bicycles
was $850, compared with $700 for unrecovered bicycles.

After leakage removal, the median cost of recovered bicycles
decreased to $800, while the median cost of unrecovered bicycles
remained at $700.

One possible explanation is that owners of expensive bicycles
may be more likely to keep purchase receipts and serial numbers.
They may also make greater efforts to recover their bicycles.

However, the dataset does not directly confirm these explanations.


3. Premises Type and Data Leakage

Before leakage removal, Outside had the highest recovery rate
at 1.36%.

After leakage removal, the recovery rate for Outside decreased
to 0.88%, while House had the highest recovery rate at 1.03%.
Apartment had a recovery rate of 0.68%.

Some offence categories, such as PROPERTY - FOUND, may contain
information recorded after a bicycle was recovered.

Removing these records reduces potential data leakage and
changes the interpretation of the results.

Differences in security conditions and reporting behavior may
also explain the differences between premises types.



4. Occurrence Year and Recovery

Earlier years generally had higher recovery rates.
For example, the recovery rate was 1.14% in 2014
and 0.33% in 2025.

Older cases may have had more time for investigation
and recovery. However, the recovery rate does not
decrease consistently every year.

Some older years also contain very few records,
which may make their recovery rates unreliable.

5. Reporting Delay and Recovery

5. Reporting Delay and Recovery

After leakage removal, the median reporting delay
was 13 hours for recovered bicycles and 23 hours
for unrecovered bicycles.

Bicycles reported within 6 hours had a recovery
rate of 1.32%, compared with 0.60% for bicycles
reported after 48 hours.

The recovery rate of the first group was approximately
2.22 times that of the last group.

Earlier reporting may provide more opportunities
for police to recover stolen bicycles.

However, recovery rates do not decrease consistently
across all reporting delay groups. This association
does not prove causation.



6. Seasonal and Location Patterns

July had the highest number of unrecovered bicycle cases
(6,195), while February had the lowest number (963).

Warmer weather may encourage more people to ride bicycles,
increasing the number of bicycles parked in public places.

Commercial premises had a median bicycle cost of $750,
compared with approximately $525 at educational premises
and $500 at transit locations.

These differences may reflect different bicycle usage patterns.

However, the dataset does not include the total number of
bicycles or cyclists at each location. Therefore, these
findings describe reported cases rather than actual theft risk.
"""
# Step 4.1: Overall Recovery Rate After Leakage Removal 计算整体找回率

print("\n--- Step 4.1: Overall Recovery Rate ---")

total_cases = len(df_bin)
recovered_cases = df_bin['IS_RECOVERED'].sum()
recovery_rate = recovered_cases / total_cases * 100

print("Total Cases:", total_cases)
print("Recovered Cases:", recovered_cases)
print("Recovery Rate (%):", round(recovery_rate, 2))


# Step 4.2: Correlation After Leakage Removal 	重新计算相关系数

print("\n--- Step 4.2: Correlation After Leakage Removal ---")

numeric_features = ['BIKE_COST', 'BIKE_SPEED', 'OCC_HOUR',
                    'OCC_YEAR', 'REPORT_DELAY_HOURS',
                    'IS_RECOVERED']

clean_corr = df_bin[numeric_features].corr()

print(clean_corr['IS_RECOVERED'].round(4))


# Step 4.3: Recovery Rate by Occurrence Year 计算每年的找回率

print("\n--- Step 4.3: Recovery Rate by Year ---")

year_summary = df_bin.groupby('OCC_YEAR')['IS_RECOVERED'].agg(
    ['count', 'sum', 'mean']
)

year_summary.columns = ['Total_Cases', 'Recovered_Count',
                        'Recovery_Rate_%']

year_summary['Recovery_Rate_%'] *= 100

print(year_summary.round(4))


# Step 4.4: Recovery Rate by Reporting Delay 按报案延迟分组

print("\n--- Step 4.4: Recovery Rate by Reporting Delay ---")

delay_data = df_bin[df_bin['REPORT_DELAY_HOURS'] >= 0].copy()

delay_data['Delay_Group'] = pd.cut(
    delay_data['REPORT_DELAY_HOURS'],
    bins=[0, 6, 12, 24, 48, np.inf],
    labels=['0-6 Hours', '6-12 Hours', '12-24 Hours',
            '24-48 Hours', 'Over 48 Hours'],
    include_lowest=True
)

delay_summary = delay_data.groupby(
    'Delay_Group', observed=True
)['IS_RECOVERED'].agg(['count', 'sum', 'mean'])

delay_summary.columns = ['Total_Cases', 'Recovered_Count',
                         'Recovery_Rate_%']

delay_summary['Recovery_Rate_%'] *= 100

print(delay_summary.round(4))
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

#%% 第六步：K-Means 分群、K 值比較與案件輪廓
"""
目的：探索地理區域，以及車價與失竊時間的案件類型。
沿用前面排除 UNKNOWN 與疑似洩漏罪名之後的 df_bin。
STATUS / IS_RECOVERED 不參與分群，只用來描述各群的找回比例。
Elbow 圖輔助觀察；在 K=2..10 中，選抽樣 Silhouette 最高的 K。
這個選擇只代表目前特徵與候選範圍內的比較，不代表唯一正確的 K。
"""

from matplotlib.colors import BoundaryNorm
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

step6_seed = 42
step6_sample_limit = 2000


def compare_kmeans(features, title):
    """在完整有效資料上訓練，用固定的同一批抽樣列比較 Silhouette。"""
    features = np.asarray(features, dtype=float)
    if not np.isfinite(features).all():
        raise ValueError(title + ': features contain missing/infinite values')
    max_k = min(10, len(features) - 1, len(np.unique(features, axis=0)))
    if max_k < 2:
        raise ValueError(title + ': need at least 3 rows and 2 distinct points')

    rng = np.random.default_rng(step6_seed)
    sample_indices = rng.choice(
        len(features), size=min(step6_sample_limit, len(features)), replace=False
    )
    rows = []
    best_model = None
    best_score = -np.inf

    # 限制執行緒數，避免小維度資料在多核心環境產生過多排程負擔。
    with threadpool_limits(limits=2):
        for k in range(1, max_k + 1):
            candidate = KMeans(n_clusters=k, random_state=step6_seed, n_init=10)
            candidate.fit(features)
            score = np.nan
            if k >= 2:
                sample_labels = candidate.labels_[sample_indices]
                if 1 < len(np.unique(sample_labels)) < len(sample_labels):
                    score = silhouette_score(features[sample_indices], sample_labels)
            rows.append({
                'K': k,
                'Inertia': candidate.inertia_,
                'Silhouette': score,
                'Silhouette_Sample_Size': len(sample_indices) if k >= 2 else 0
            })
            if np.isfinite(score) and score > best_score:
                best_score = score
                best_model = candidate

    if best_model is None:
        raise ValueError(title + ': no valid Silhouette comparison available')
    scores = pd.DataFrame(rows)
    best_k = best_model.n_clusters
    print('\n--- ' + title + ': K comparison ---')
    print(scores.round(4).to_string(index=False))
    print('Selected K:', best_k, '| Sample Silhouette:', round(best_score, 4))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(scores['K'], scores['Inertia'], marker='o')
    axes[0].set_title('Elbow Method')
    axes[0].set_ylabel('Inertia (within-cluster squared distance)')
    axes[1].plot(scores['K'], scores['Silhouette'], marker='o', color='teal')
    axes[1].set_title('Silhouette (fixed sample, n=%d)' % len(sample_indices))
    axes[1].set_ylabel('Mean Silhouette Score')
    for ax in axes:
        ax.axvline(best_k, color='gray', linestyle='--', label='Selected K=%d' % best_k)
        ax.set_xlabel('Number of clusters (K)')
        ax.set_xticks(scores['K'])
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()
    plt.close(fig)
    return best_model, scores


def cluster_summary(data):
    """總案件數包含 STOLEN 與 RECOVERED，避免把兩者都標成未找回案件。"""
    summary = data.groupby('clust').agg(
        Total_Cases=('STATUS', 'size'),
        Recovered_Count=('IS_RECOVERED', 'sum'),
        Median_Cost=('BIKE_COST', 'median')
    )
    summary['Stolen_Count'] = summary['Total_Cases'] - summary['Recovered_Count']
    summary['Recovery_Rate_%'] = (
        summary['Recovered_Count'] / summary['Total_Cases'] * 100
    )
    return summary[['Total_Cases', 'Stolen_Count', 'Recovered_Count',
                    'Recovery_Rate_%', 'Median_Cost']]


print('\n--- Step 6: Clustering ---')
step6_data = df_bin.copy()
for column in ['LONG_WGS84', 'LAT_WGS84', 'BIKE_COST', 'OCC_HOUR']:
    step6_data[column] = pd.to_numeric(step6_data[column], errors='coerce')
step6_data['IS_RECOVERED'] = (step6_data['STATUS'] == 'RECOVERED').astype(int)

# 6.1 地理分群：用大多倫多周邊的合理範圍排除 (0,0)、缺失及明顯異常座標。
# 這是座標品質篩選，不是依行政邊界進行 point-in-polygon 判斷。
geo_cond = (
    step6_data['LAT_WGS84'].between(43.5, 43.9)
    & step6_data['LONG_WGS84'].between(-79.7, -79.0)
)
df_geo = step6_data.loc[geo_cond].copy()
# 無效車價不影響地理分群，但不列入各區車價中位數。
df_geo['BIKE_COST'] = df_geo['BIKE_COST'].where(df_geo['BIKE_COST'] > 0)
if len(df_geo) < 3:
    raise ValueError('Step 6: insufficient valid geographic records')

# 用本地平面近似將經緯度轉成公里，保留東西/南北距離的大致比例。
# 比起分別 Min-Max 縮放兩軸，更容易解釋為地理距離；不是精確測地距離。
lat_origin = df_geo['LAT_WGS84'].mean()
lon_origin = df_geo['LONG_WGS84'].mean()
geo_coords = pd.DataFrame({
    'East_km': (df_geo['LONG_WGS84'] - lon_origin) * 111.32 * np.cos(np.radians(lat_origin)),
    'North_km': (df_geo['LAT_WGS84'] - lat_origin) * 111.32
}, index=df_geo.index)

model_km, geo_k_scores = compare_kmeans(geo_coords, 'Geographic Clustering')
df_geo['clust'] = model_km.labels_
geo_summary = cluster_summary(df_geo)
geo_summary = geo_summary.join(df_geo.groupby('clust').agg(
    Mean_Longitude=('LONG_WGS84', 'mean'),
    Mean_Latitude=('LAT_WGS84', 'mean')
))
print('\n--- Geographic cluster profiles ---')
print(geo_summary.round(4).to_string())
print('Excluded invalid coordinates:', len(step6_data) - len(df_geo))

geo_k = model_km.n_clusters
cmap_geo = plt.get_cmap('tab10', geo_k)
norm_geo = BoundaryNorm(np.arange(geo_k + 1) - 0.5, geo_k)
fig, ax = plt.subplots(figsize=(9, 7))
points = ax.scatter(df_geo['LONG_WGS84'], df_geo['LAT_WGS84'],
                    c=df_geo['clust'], cmap=cmap_geo, norm=norm_geo, s=6, alpha=0.45)
for cluster, row in geo_summary.iterrows():
    ax.annotate(str(cluster), (row['Mean_Longitude'], row['Mean_Latitude']),
                fontsize=12, weight='bold', bbox=dict(facecolor='white', alpha=0.8))
ax.set_aspect(1 / np.cos(np.radians(lat_origin)))
ax.set_title('Toronto Bike Cases: Geographic Zones (K=%d)' % geo_k)
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
fig.colorbar(points, ax=ax, ticks=range(geo_k), label='Cluster (category ID)')
fig.tight_layout()
plt.show()
plt.close(fig)

# 6.2 車價與失竊時段分群：只保留正車價、整數且介於 0..23 的有效時段。
# 車價缺失、0 或負值不補成典型價格，以免產生人造的價格群。
# log1p 壓縮高價離群值的影響；不直接把 $120,000 當成一般車價尺度。
cost_time_cond = (
    np.isfinite(step6_data['BIKE_COST']) & (step6_data['BIKE_COST'] > 0)
    & step6_data['OCC_HOUR'].between(0, 23)
    & (step6_data['OCC_HOUR'] % 1 == 0)
)
df_cost_time = step6_data.loc[cost_time_cond].copy()
if len(df_cost_time) < 3:
    raise ValueError('Step 6: insufficient valid cost/time records')

cost_scaler = StandardScaler()
cost_scaled = cost_scaler.fit_transform(np.log1p(df_cost_time[['BIKE_COST']])).ravel()
hour_angle = 2 * np.pi * df_cost_time['OCC_HOUR'].to_numpy() / 24
# sin/cos 保持時鐘的圓形距離：23 點與 0 點相鄰，不把午夜當成人為斷點。
# 使用一個標準化車價維度與單位圓時段特徵；不同權重可能得到不同分群。
cost_time_features = np.column_stack([cost_scaled, np.sin(hour_angle), np.cos(hour_angle)])
model_cost_time, cost_time_k_scores = compare_kmeans(
    cost_time_features, 'Bike Cost and Occurrence Time Clustering'
)
df_cost_time['clust'] = model_cost_time.labels_
cost_time_summary = cluster_summary(df_cost_time)
cost_time_summary['Modal_Hour'] = df_cost_time.groupby('clust')['OCC_HOUR'].agg(
    lambda hours: int(hours.mode().iloc[0])
)
cost_time_summary['Cost_Q25'] = df_cost_time.groupby('clust')['BIKE_COST'].quantile(0.25)
cost_time_summary['Cost_Q75'] = df_cost_time.groupby('clust')['BIKE_COST'].quantile(0.75)
print('\n--- Cost/time cluster profiles ---')
print(cost_time_summary.round(4).to_string())
print('Excluded missing/invalid cost or hour:', len(step6_data) - len(df_cost_time))

# 顯示最多 8,000 筆，降低圖面重疊；模型與統計仍使用全部有效資料。
plot_cost_time = df_cost_time.sample(n=min(8000, len(df_cost_time)), random_state=step6_seed)
cost_time_k = model_cost_time.n_clusters
fig, ax = plt.subplots(figsize=(10, 6))
points = ax.scatter(plot_cost_time['OCC_HOUR'], plot_cost_time['BIKE_COST'],
                    c=plot_cost_time['clust'], s=8, alpha=0.3,
                    cmap=plt.get_cmap('tab10', cost_time_k),
                    norm=BoundaryNorm(np.arange(cost_time_k + 1) - 0.5, cost_time_k))
ax.set_yscale('log')
ax.set_xticks(range(0, 24, 2))
ax.set_xlabel('Occurrence Hour (23:00 and 00:00 are adjacent in the model)')
ax.set_ylabel('Bike Cost (CAD, logarithmic axis)')
ax.set_title('Cost / Time Case Types (K=%d; plotted sample n=%d)' %
             (cost_time_k, len(plot_cost_time)))
fig.colorbar(points, ax=ax, ticks=range(cost_time_k), label='Cluster (category ID)')
fig.tight_layout()
plt.show()
plt.close(fig)

print('Interpret clusters using their profiles; cluster IDs have no high/low ordering.')
print('These are reported-case groups, not population theft-risk or causal recovery estimates.')
