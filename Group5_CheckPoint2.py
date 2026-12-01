# -*- coding: utf-8 -*-
"""
Question: What correlation did you find between the stolen bike. Same thing for recovered bike. Why?

@author: Group 5
@author: Po-Kai Chao
@author: Chia Chun Chen
@author: Ruifeng Jin
@author: Huiyu (Diana) Ren
@author: Xinya Tang
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

"""
load data
"""
if '__file__' in globals():
    path = os.path.dirname(os.path.abspath(__file__))
else:
    path = os.getcwd()

filename = "Bicycle_Thefts_Open_Data_-8919999175893776292.csv"
fullpath = os.path.join(path, filename)

df = pd.read_csv(fullpath)
print("Raw dataset shape (rows, columns):", df.shape)

#%% Step 1: Initial Exploration via Pearson Correlation

# Filter out UNKNOWN records and create binary target variable (1 = RECOVERED, 0 = STOLEN)
cond_stolen = (df['STATUS'] == 'STOLEN')
cond_recovered = (df['STATUS'] == 'RECOVERED')
df_bin = df[cond_stolen | cond_recovered].copy()
df_bin['IS_RECOVERED'] = np.where(df_bin['STATUS'] == 'RECOVERED', 1, 0)

# Inspect class distribution of the binary target variable
print("\n--- Step 1: Binary Target (IS_RECOVERED) Class Distribution ---")
print(df_bin['IS_RECOVERED'].value_counts())

# Select numeric columns and compute Pearson correlation with IS_RECOVERED
numeric_df = df_bin.select_dtypes(include=[np.number])
corr_with_target = numeric_df.corr()['IS_RECOVERED'].sort_values(ascending=False)

print("\n--- Step 1 Results: Pearson Correlation of Numeric Features with IS_RECOVERED ---")
print(corr_with_target)

"""
All numeric features show near-zero correlation coefficients with IS_RECOVERED.
This occurs due to:
  1. Class imbalance (99.0% STOLEN vs. 1.0% RECOVERED), which attenuates linear correlation.
  2. Potential non-linear relationships and the exclusion of key categorical features
     (e.g., PREMISES_TYPE, BIKE_TYPE, PRIMARY_OFFENCE).
"""

#%% Step 2: Group-Level Comparisons (Groupby) & Recovery Rate Analysis (Crosstab)

# --- 1. Compare Median Numeric Features by STATUS ---
# Use the median rather than the mean because it is less affected by extreme price outliers
cols_to_check = ['BIKE_COST', 'BIKE_SPEED', 'OCC_HOUR', 'OCC_YEAR']

print("\n--- STOLEN vs RECOVERED Medians (Robust Against Outliers) ---")
print(df_bin.groupby('STATUS')[cols_to_check].median())

# --- Calculate Reporting Delay (in Hours) by STATUS ---
occ_dt = pd.to_datetime(df_bin['OCC_DATE'], errors='coerce').dt.normalize()
rep_dt = pd.to_datetime(df_bin['REPORT_DATE'], errors='coerce').dt.normalize()
df_bin['REPORT_DELAY_HOURS'] = (rep_dt - occ_dt).dt.days * 24 + (df_bin['REPORT_HOUR'] - df_bin['OCC_HOUR'])
df_delay_valid = df_bin[df_bin['REPORT_DELAY_HOURS'] >= 0]

print("\n--- STOLEN vs RECOVERED Reporting Delay in Hours (Median & Mean) ---")
print(df_delay_valid.groupby('STATUS')['REPORT_DELAY_HOURS'].agg(['count', 'median', 'mean']))

"""
1. Value & Specs: Recovered bikes have a higher median cost ($850 vs. $700) and
   more gears (16 vs. 12 speeds), suggesting owners of pricier bikes track them more actively.
2. Time & Year: Occurrence hour is identical (14:00), while recovered cases skew
   slightly older (2018 vs. 2019) due to a longer window for police recovery.
3. Reporting Delay: Recovered bikes are reported much faster—median 8.0 hrs vs.
   23.0 hrs (mean 105.1 vs. 236.1 hrs). Note: Will be re-verified after leakage removal.
"""


# --- 2. Categorical Recovery Rates (Crosstab) ---
# Recovery rate by premises type (PREMISES_TYPE)
table_premises = pd.crosstab(df_bin['PREMISES_TYPE'], df_bin['STATUS'])
table_premises['Total'] = table_premises['RECOVERED'] + table_premises['STOLEN']
table_premises['Recovery_Rate_%'] = (table_premises['RECOVERED'] / table_premises['Total']) * 100
table_premises = table_premises.sort_values(by='Recovery_Rate_%', ascending=False)

print("\n--- Recovery Rate (%) by Premises Type ---")
print(table_premises)

# Recovery rate by bike type (BIKE_TYPE)
table_type = pd.crosstab(df_bin['BIKE_TYPE'], df_bin['STATUS'])
table_type['Total'] = table_type['RECOVERED'] + table_type['STOLEN']
table_type['Recovery_Rate_%'] = (table_type['RECOVERED'] / table_type['Total']) * 100
# Filter to bike types with at least 50 cases to avoid small-sample distortion
table_type_filtered = table_type[table_type['Total'] >= 50]
table_type_filtered = table_type_filtered.sort_values(by='Recovery_Rate_%', ascending=False)

print("\n--- Recovery Rate (%) by Major Bike Type (Total >= 50) ---")
print(table_type_filtered.head(10))

"""
1. Premises Type: Outside (1.36%) and House (1.20%) initially show the highest recovery
   rates, while Apartment (0.74%) and Educational (0.39%) are much lower.
2. Bike Type: Distinctive or higher-value types—BMX (2.14%), Road/Racer (1.43%), and
   Electric (1.25%)—recover more often than Regular (0.76%) or Folding (0.51%) bikes.
"""

# --- 3. Data Leakage Detection & Cleaning ---
# Check recovery rate by primary offence to detect post-recovery entries (data leakage)
table_offence = pd.crosstab(df_bin['PRIMARY_OFFENCE'], df_bin['STATUS'])
table_offence['Total'] = table_offence['RECOVERED'] + table_offence['STOLEN']
table_offence['Recovery_Rate_%'] = (table_offence['RECOVERED'] / table_offence['Total']) * 100
table_offence_filtered = table_offence[table_offence['Total'] >= 50]
table_offence_filtered = table_offence_filtered.sort_values(by='Recovery_Rate_%', ascending=False)

print("\n--- Recovery Rate (%) by Primary Offence (Data Leakage Check) ---")
print(table_offence_filtered.head(6))


# Remove rows recorded only after a bike is found or seized (their dates/locations reflect
# recovery rather than theft); keep FTC (Fail To Comply) offences as they are not clearly post-recovery
leak_offences = ['PROPERTY - FOUND', 'PROPERTY - RECOVERED',
                 'POSSESSION PROPERTY OBC UNDER', 'POSSESSION PROPERTY OBC OVER',
                 'TRAFFICKING PROPERTY OBC UNDER']

df_bin_raw = df_bin.copy()  # Save pre-cleaning data for before-vs-after comparison
leak_cond = df_bin['PRIMARY_OFFENCE'].isin(leak_offences)

print("\n--- Removed Data Leakage Rows by STATUS ---")
print(df_bin[leak_cond]['STATUS'].value_counts())

df_bin = df_bin[~leak_cond].copy()
print("Rows before cleaning:", len(df_bin_raw), "| Rows after cleaning:", len(df_bin))

# Comparison 1: Recovery rate (%) by premises type (Before vs After)
table_premises_clean = pd.crosstab(df_bin['PREMISES_TYPE'], df_bin['STATUS'])
table_premises_clean['Total'] = table_premises_clean['RECOVERED'] + table_premises_clean['STOLEN']
table_premises_clean['Recovery_Rate_%'] = (table_premises_clean['RECOVERED'] / table_premises_clean['Total']) * 100

premises_compare = pd.DataFrame({
    'Before_Rate_%': table_premises['Recovery_Rate_%'],
    'After_Rate_%': table_premises_clean['Recovery_Rate_%']
}).sort_values(by='After_Rate_%', ascending=False)
print("\n--- Before vs After Comparison 1: Recovery Rate (%) by Premises Type ---")
print(premises_compare)

# Comparison 2: Median bike cost (Before vs After)
cost_compare = pd.DataFrame({
    'Before_Median_Cost': df_bin_raw.groupby('STATUS')['BIKE_COST'].median(),
    'After_Median_Cost': df_bin.groupby('STATUS')['BIKE_COST'].median()
})
print("\n--- Before vs After Comparison 2: Median Bike Cost ---")
print(cost_compare)

# Comparison 3: Reporting delay in hours (Before vs After)
df_delay_clean = df_bin[df_bin['REPORT_DELAY_HOURS'] >= 0]
delay_compare = pd.DataFrame({
    'Before_Median_Hrs': df_delay_valid.groupby('STATUS')['REPORT_DELAY_HOURS'].median(),
    'After_Median_Hrs': df_delay_clean.groupby('STATUS')['REPORT_DELAY_HOURS'].median(),
    'Before_Mean_Hrs': df_delay_valid.groupby('STATUS')['REPORT_DELAY_HOURS'].mean(),
    'After_Mean_Hrs': df_delay_clean.groupby('STATUS')['REPORT_DELAY_HOURS'].mean()
})
print("\n--- Before vs After Comparison 3: Reporting Delay (Hours) ---")
print(delay_compare.to_string())

"""
1. Leakage Identified: PROPERTY - FOUND (68.9%) and POSSESSION PROPERTY OBC UNDER (50.0%)
   are logged only after police find or seize a bike. Removing 5 such offences drops 147 rows
   (85 RECOVERED, 62 STOLEN), leaving 40,610 clean records for all subsequent steps.
2. Premises Shift: Outside drops from 1.36% to 0.88% once street-found bikes are removed,
   making House the highest (1.03%)—about 1.5x higher than Apartment (0.68%).
3. Robust Signals: Both the cost gap ($800 vs. $700) and faster reporting (median 13.0 vs.
   23.0 hrs; mean 123.8 vs. 236.0 hrs) shrink slightly but still hold after cleaning.
"""

# --- 4. Internal Patterns of Stolen Bikes (STOLEN Only) ---
# Isolate STOLEN cases to examine internal correlations across location, cost, time, and season
df_stolen = df_bin[df_bin['STATUS'] == 'STOLEN']

print("\n--- Stolen Bikes: Theft Count, Median Cost, and Median Hour by Premises Type ---")
stolen_by_premises = df_stolen.groupby('PREMISES_TYPE').agg(
    Count=('STATUS', 'count'),
    Median_Cost=('BIKE_COST', 'median'),
    Median_Hour=('OCC_HOUR', 'median')
).sort_values(by='Count', ascending=False)
print(stolen_by_premises)

print("\n--- Stolen Bikes: Monthly Theft Count (Seasonality Check) ---")
print(df_stolen['OCC_MONTH'].value_counts())

"""
1. Location & Bike Profile: Outside (11,640) and Apartment (10,022) account for 53.8%
   of all thefts. Commercial ($750) and Apartment ($733) thefts involve pricier bikes,
   while Transit ($500, 11:00) and Educational ($525, 13:00) reflect daytime commuter bikes.
2. Seasonality: Thefts peak in summer—June to September accounts for 56.3% of all cases,
   with July (6,195) over 6.4x higher than February (963) as warmer weather increases
   cycling volume and outdoor parking exposure.
"""

"""
Conclusion:
Although overall bike recovery is under 1%, the most actionable factor for getting
a stolen bike back is reporting it to the police as soon as possible (median 13 hrs
vs. 23 hrs), alongside higher bike value ($800 vs. $700) and house premises (1.03%).
"""

#%% Step 3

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

premises_compare.plot(kind='bar', figsize=(9, 4), color=['lightgray', 'teal'])
plt.title('Evidence 2: Recovery Rate (%) by Premises Type (Before vs After Leakage Removal)')
plt.xlabel('Premises Type')
plt.ylabel('Recovery Rate (%)')
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# Evidence 3: Recovery Rate by Bike Type (After Leakage Removal)
table_bike_type = pd.crosstab(
    df_bin['BIKE_TYPE'].fillna('Unknown'),
    df_bin['STATUS']
)

for status in ['STOLEN', 'RECOVERED']:
    if status not in table_bike_type.columns:
        table_bike_type[status] = 0

table_bike_type = table_bike_type[['STOLEN', 'RECOVERED']]

table_bike_type = table_bike_type[table_bike_type.sum(axis=1) >= 50]

bike_type_rate = table_bike_type.div(
    table_bike_type.sum(axis=1).astype(float),
    axis=0
) * 100

bike_type_rate = bike_type_rate.sort_values(
    by='RECOVERED',
    ascending=False
)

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
# Step 4.1: Overall Recovery Rate After Leakage Removal 

print("\n--- Step 4.1: Overall Recovery Rate ---")

total_cases = len(df_bin)
recovered_cases = df_bin['IS_RECOVERED'].sum()
recovery_rate = recovered_cases / total_cases * 100

print("Total Cases:", total_cases)
print("Recovered Cases:", recovered_cases)
print("Recovery Rate (%):", round(recovery_rate, 2))


# Step 4.2: Correlation After Leakage Removal 	
print("\n--- Step 4.2: Correlation After Leakage Removal ---")

numeric_features = ['BIKE_COST', 'BIKE_SPEED', 'OCC_HOUR',
                    'OCC_YEAR', 'REPORT_DELAY_HOURS',
                    'IS_RECOVERED']

clean_corr = df_bin[numeric_features].corr()

print(clean_corr['IS_RECOVERED'].round(4))


# Step 4.3: Recovery Rate by Occurrence Year

print("\n--- Step 4.3: Recovery Rate by Year ---")

year_summary = df_bin.groupby('OCC_YEAR')['IS_RECOVERED'].agg(
    ['count', 'sum', 'mean']
)

year_summary.columns = ['Total_Cases', 'Recovered_Count',
                        'Recovery_Rate_%']

year_summary['Recovery_Rate_%'] *= 100

print(year_summary.round(4))


# Step 4.4: Recovery Rate by Reporting Delay 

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


#%% Step 5

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
from sklearn import metrics

selected_features = ['BIKE_COST', 'BIKE_SPEED', 'OCC_HOUR', 'OCC_YEAR', 'PREMISES_TYPE', 'BIKE_TYPE']
dt_data = df_bin[selected_features + ['IS_RECOVERED']].copy()

dt_data['BIKE_COST'] = dt_data['BIKE_COST'].fillna(dt_data['BIKE_COST'].median())
dt_data['BIKE_SPEED'] = dt_data['BIKE_SPEED'].fillna(dt_data['BIKE_SPEED'].median())
dt_data['PREMISES_TYPE'] = dt_data['PREMISES_TYPE'].fillna('Unknown')
dt_data['BIKE_TYPE'] = dt_data['BIKE_TYPE'].fillna('Unknown')

X = dt_data[selected_features]
Y = dt_data['IS_RECOVERED']

X = pd.get_dummies(X, drop_first=True)

trainX, testX, trainY, testY = train_test_split(X, Y, test_size=0.2, random_state=99, stratify=Y)

dt_basic = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=3,
    min_samples_split=20,
    class_weight='balanced',
    random_state=99
)
dt_basic.fit(trainX, trainY)

testY_predict = dt_basic.predict(testX)
print("\n--- Baseline Decision Tree Test Accuracy & Confusion Matrix ---")
print("Accuracy:", metrics.accuracy_score(testY, testY_predict))
print("Confusion Matrix (Rows = Actual [STOLEN, RECOVERED], Cols = Predicted [STOLEN, RECOVERED]):")
print(metrics.confusion_matrix(testY, testY_predict))

importances = pd.Series(dt_basic.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=False)
print("\n--- Decision Tree Feature Importance Ranking (Top 8) ---")
print(importances.head(8))

plt.figure(figsize=(14, 6))
plot_tree(dt_basic, feature_names=list(X.columns), class_names=['STOLEN', 'RECOVERED'], filled=True, fontsize=8)
plt.title('Basic Decision Tree (max_depth=3, Balanced Weight)')
plt.show()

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

#%% Step 6

from matplotlib.colors import BoundaryNorm
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

step6_seed = 42
step6_sample_limit = 2000


def compare_kmeans(features, title):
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

geo_cond = (
    step6_data['LAT_WGS84'].between(43.5, 43.9)
    & step6_data['LONG_WGS84'].between(-79.7, -79.0)
)
df_geo = step6_data.loc[geo_cond].copy()
df_geo['BIKE_COST'] = df_geo['BIKE_COST'].where(df_geo['BIKE_COST'] > 0)
if len(df_geo) < 3:
    raise ValueError('Step 6: insufficient valid geographic records')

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
