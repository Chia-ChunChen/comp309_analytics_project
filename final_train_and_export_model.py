# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Model Comparison, Evaluation & Serialization
@author: Group 5
@author: Po-Kai Chao
@author: Chia Chun Chen
@author: Ruifeng Jin
@author: Huiyu (Diana) Ren
@author: Xinya Tang
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics


# =========================================================
# 1. Load Dataset & Apply Group 5 Cleaning Rules
# =========================================================
if '__file__' in globals():
    path = os.path.dirname(os.path.abspath(__file__))
else:
    path = os.getcwd()

filename = "Bicycle_Thefts_Open_Data_-8919999175893776292.csv"
fullpath = os.path.join(path, filename)

df = pd.read_csv(fullpath)
print("Raw dataset shape:", df.shape)

# Print basic missing value summary (useful for report Section 3)
missing_counts = df.isnull().sum()
missing_table = pd.DataFrame({
    'Missing_Count': missing_counts,
    'Missing_%': (missing_counts / len(df) * 100).round(2)
})
print("\n--- Missing Values Summary (Columns with Missing Data) ---")
print(missing_table[missing_table['Missing_Count'] > 0])

# Step A: Keep only STOLEN and RECOVERED (exclude UNKNOWN)
df_bin = df[df['STATUS'].isin(['STOLEN', 'RECOVERED'])].copy()
df_bin['IS_RECOVERED'] = np.where(df_bin['STATUS'] == 'RECOVERED', 1, 0)

# Step B: Remove post-recovery data leakage rows (5 offences)
leak_offences = [
    'PROPERTY - FOUND',
    'PROPERTY - RECOVERED',
    'POSSESSION PROPERTY OBC UNDER',
    'POSSESSION PROPERTY OBC OVER',
    'TRAFFICKING PROPERTY OBC UNDER'
]
df_clean = df_bin[~df_bin['PRIMARY_OFFENCE'].isin(leak_offences)].copy()

# Step C: Feature engineering - Reporting delay in hours
occ_dt = pd.to_datetime(df_clean['OCC_DATE'], errors='coerce').dt.normalize()
rep_dt = pd.to_datetime(df_clean['REPORT_DATE'], errors='coerce').dt.normalize()
df_clean['REPORT_DELAY_HOURS'] = (
    (rep_dt - occ_dt).dt.days * 24 + (df_clean['REPORT_HOUR'] - df_clean['OCC_HOUR'])
)
# Replace invalid negative delays with NaN (handled by SimpleImputer later)
df_clean['REPORT_DELAY_HOURS'] = df_clean['REPORT_DELAY_HOURS'].where(
    df_clean['REPORT_DELAY_HOURS'] >= 0
)

print("\nClean dataset shape:", df_clean.shape)
print("Target distribution:\n", df_clean['IS_RECOVERED'].value_counts())


# =========================================================
# 2. Feature Selection & Stratified Train/Test Split (80/20)
# =========================================================
numeric_features = ['BIKE_COST', 'BIKE_SPEED', 'OCC_HOUR', 'OCC_YEAR', 'REPORT_DELAY_HOURS']
categorical_features = ['PREMISES_TYPE', 'BIKE_TYPE']
feature_cols = numeric_features + categorical_features

X = df_clean[feature_cols].copy()
y = df_clean['IS_RECOVERED'].copy()

trainX, testX, trainY, testY = train_test_split(
    X, y, test_size=0.2, random_state=99, stratify=y
)
print(f"\nTrain shape: {trainX.shape} | Test shape: {testX.shape}")


# =========================================================
# 3. Preprocessing Pipeline (Reusable for Single-Row Flask Input)
# =========================================================
def build_preprocessor():
    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    return ColumnTransformer([
        ('num', num_pipe, numeric_features),
        ('cat', cat_pipe, categorical_features)
    ])


# =========================================================
# 4. Tune Decision Tree Max Depth via 10-Fold Stratified CV
# =========================================================
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=99)

best_dt_depth = 2
best_dt_cv_f1 = -1.0

for depth in range(1, 11):
    dt_candidate = Pipeline([
        ('preprocess', build_preprocessor()),
        ('classifier', DecisionTreeClassifier(
            criterion='entropy',
            max_depth=depth,
            min_samples_split=20,
            class_weight='balanced',
            random_state=99
        ))
    ])
    mean_f1 = np.mean(cross_val_score(dt_candidate, trainX, trainY, scoring='f1', cv=cv))
    if mean_f1 > best_dt_cv_f1:
        best_dt_cv_f1 = mean_f1
        best_dt_depth = depth

print(f"\nBest Decision Tree max_depth from 10-Fold CV (by F1): {best_dt_depth}")


# =========================================================
# 5. Train & Compare Models (Logistic Regression, Decision Tree, Random Forest)
# =========================================================
models = {
    'Logistic Regression': Pipeline([
        ('preprocess', build_preprocessor()),
        ('classifier', LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=99
        ))
    ]),
    f'Decision Tree (depth={best_dt_depth})': Pipeline([
        ('preprocess', build_preprocessor()),
        ('classifier', DecisionTreeClassifier(
            criterion='entropy',
            max_depth=best_dt_depth,
            min_samples_split=20,
            class_weight='balanced',
            random_state=99
        ))
    ])
}

results = []
fitted_models = {}
roc_data = {}

for name, pipe in models.items():
    # 10-Fold CV ROC AUC on training set
    cv_auc = np.mean(cross_val_score(pipe, trainX, trainY, scoring='roc_auc', cv=cv))

    # Fit on full training set and evaluate on unseen test set
    pipe.fit(trainX, trainY)
    test_pred = pipe.predict(testX)
    test_prob = pipe.predict_proba(testX)[:, 1]

    acc = metrics.accuracy_score(testY, test_pred)
    prec = metrics.precision_score(testY, test_pred, zero_division=0)
    rec = metrics.recall_score(testY, test_pred, zero_division=0)
    f1 = metrics.f1_score(testY, test_pred, zero_division=0)
    auc_score = metrics.roc_auc_score(testY, test_prob)
    cm = metrics.confusion_matrix(testY, test_pred)

    results.append({
        'Model': name,
        'CV_ROC_AUC': round(cv_auc, 4),
        'Test_ROC_AUC': round(auc_score, 4),
        'Test_Accuracy': round(acc, 4),
        'Test_Recall': round(rec, 4),
        'Test_Precision': round(prec, 4),
        'Test_F1': round(f1, 4)
    })

    fitted_models[name] = (pipe, cm)
    fpr, tpr, _ = metrics.roc_curve(testY, test_prob)
    roc_data[name] = (fpr, tpr, auc_score)

comparison_df = pd.DataFrame(results).sort_values(by='Test_ROC_AUC', ascending=False)
print("\n================ MODEL COMPARISON TABLE ================")
print(comparison_df.to_string(index=False))


# =========================================================
# 6. Visualizations: Combined ROC Curve & Confusion Matrices
# =========================================================
# Plot 1: All Models ROC Curve
plt.figure(figsize=(8, 6))
for name, (fpr, tpr, auc_score) in roc_data.items():
    plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {auc_score:.4f})')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison (Unseen Test Set)')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Plot 2: Side-by-side Confusion Matrices
fig, axes = plt.subplots(1, len(fitted_models), figsize=(15, 4))
for ax, (name, (_, cm)) in zip(axes, fitted_models.items()):
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', ax=ax,
        xticklabels=['STOLEN (0)', 'RECOVERED (1)'],
        yticklabels=['STOLEN (0)', 'RECOVERED (1)']
    )
    ax.set_title(name)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
plt.suptitle('Confusion Matrices on Unseen Test Set')
plt.tight_layout()
plt.show()


# =========================================================
# 7. Select Best Model & Serialize with pickle
# =========================================================
best_model_name = comparison_df.iloc[0]['Model']
best_pipeline, _ = fitted_models[best_model_name]

print(f"\n>>> Selected Best Model for Deployment (Highest Test ROC AUC): {best_model_name}")

artifact = {
    'model': best_pipeline,
    'model_name': best_model_name,
    'features': feature_cols
}

model_path = os.path.join(path, 'bike_best_model.pkl')
with open(model_path, 'wb') as f:
    pickle.dump(artifact, f)

print(f"Model saved successfully to: {model_path}")


# =========================================================
# 8. Export Unseen Test Samples for Postman Live Demo
# =========================================================
# Pick 2 actual RECOVERED and 2 actual STOLEN records from unseen testX
test_combined = testX.copy()
test_combined['ACTUAL_IS_RECOVERED'] = testY.values

sample_rec = test_combined[test_combined['ACTUAL_IS_RECOVERED'] == 1].dropna().head(2)
sample_sto = test_combined[test_combined['ACTUAL_IS_RECOVERED'] == 0].dropna().head(2)
sample_for_postman = pd.concat([sample_rec, sample_sto])[feature_cols]

sample_json_path = os.path.join(path, 'sample_test_cases.json')
sample_records = sample_for_postman.to_dict(orient='records')
with open(sample_json_path, 'w', encoding='utf-8') as f:
    json.dump(sample_records, f, indent=2)

print(f"Unseen test samples for Postman saved to: {sample_json_path}")


#%% =========================================================
# 9. Unsupervised Learning - K-Means Clustering
# Appendix B - Xinya Tang
# =========================================================

from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import silhouette_score


# =========================================================
# 9.1 Geographic Zones - K-Means Clustering
# =========================================================

# Select geographic features from cleaned dataset
geo_data = df_clean[
    ['LONG_WGS84', 'LAT_WGS84', 'IS_RECOVERED']
].copy()

# Remove missing and invalid coordinates
geo_data = geo_data.dropna()

geo_data = geo_data[
    geo_data['LONG_WGS84'].between(-79.7, -79.0) &
    geo_data['LAT_WGS84'].between(43.5, 43.9)
].copy()

# Select clustering features
geo_X = geo_data[['LONG_WGS84', 'LAT_WGS84']]

# Min-Max Normalization
geo_scaler = MinMaxScaler()
geo_X_scaled = geo_scaler.fit_transform(geo_X)

# Evaluate different K values
geo_k_results = []

for k in range(1, 11):

    km = KMeans(
        n_clusters=k,
        random_state=99,
        n_init=10
    )

    labels = km.fit_predict(geo_X_scaled)

    j_score = km.inertia_

    if k >= 2:
        sil_score = silhouette_score(
            geo_X_scaled,
            labels,
            sample_size=min(5000, len(geo_data)),
            random_state=99
        )
    else:
        sil_score = np.nan

    geo_k_results.append([
        k,
        j_score,
        sil_score
    ])

geo_k_table = pd.DataFrame(
    geo_k_results,
    columns=['K', 'J-score', 'Silhouette Score']
)

print("\n--- Geographic Clustering: K Evaluation ---")
print(geo_k_table.to_string(index=False))


# Select K based on highest Silhouette Score
best_geo_k = int(
    geo_k_table.loc[
        geo_k_table['Silhouette Score'].idxmax(),
        'K'
    ]
)

print("\nSelected Geographic K:", best_geo_k)


# Geographic Elbow Method
plt.figure(figsize=(8, 5))

plt.plot(
    geo_k_table['K'],
    geo_k_table['J-score'],
    marker='o'
)

plt.xlabel('Number of Clusters (K)')
plt.ylabel('J-score (Inertia)')
plt.title('Geographic Clustering: Elbow Method')
plt.xticks(range(1, 11))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# Geographic Silhouette Analysis
plt.figure(figsize=(8, 5))

plt.plot(
    geo_k_table['K'],
    geo_k_table['Silhouette Score'],
    marker='o',
    color='teal'
)

plt.axvline(
    x=best_geo_k,
    color='gray',
    linestyle='--',
    label=f'Selected K = {best_geo_k}'
)

plt.xlabel('Number of Clusters (K)')
plt.ylabel('Silhouette Score')
plt.title('Geographic Clustering: Silhouette Analysis')
plt.xticks(range(2, 11))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# Train final geographic K-Means model
geo_kmeans = KMeans(
    n_clusters=best_geo_k,
    random_state=99,
    n_init=10
)

geo_data['Cluster'] = geo_kmeans.fit_predict(
    geo_X_scaled
)

# Geographic cluster summary
geo_summary = geo_data.groupby('Cluster').agg(
    Total_Cases=('IS_RECOVERED', 'size'),
    Recovered_Cases=('IS_RECOVERED', 'sum'),
    Recovery_Rate=('IS_RECOVERED', 'mean')
)

geo_summary['Recovery_Rate'] *= 100

print("\n--- Section 9.1: Geographic Clustering ---")
print("Number of records:", len(geo_data))
print("Selected K:", best_geo_k)
print("J-score:", geo_kmeans.inertia_)
print("\nGeographic Cluster Summary:")
print(geo_summary.round(4))


# Convert cluster centers to original coordinates
geo_centers = geo_scaler.inverse_transform(
    geo_kmeans.cluster_centers_
)

# Geographic cluster visualization
plt.figure(figsize=(10, 7))

sns.scatterplot(
    data=geo_data,
    x='LONG_WGS84',
    y='LAT_WGS84',
    hue='Cluster',
    palette='Set2',
    s=12,
    alpha=0.6
)

plt.scatter(
    geo_centers[:, 0],
    geo_centers[:, 1],
    marker='X',
    s=180,
    color='black',
    label='Cluster Centers'
)

plt.title(
    f'Toronto Bike Cases: Geographic Zones (K={best_geo_k})'
)

plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.legend(title='Cluster')
plt.tight_layout()
plt.show()


# =========================================================
# 9.2 Cost / Time Case Types - K-Means Clustering
# =========================================================

# Select cost and time features
ct_data = df_clean[
    ['BIKE_COST', 'OCC_HOUR', 'IS_RECOVERED']
].copy()

# Remove missing values
ct_data = ct_data.dropna()

print("\n--- Zero Bike Cost Audit ---")

print("Zero cost records:",
      (ct_data['BIKE_COST'] == 0).sum())

print("Positive cost records:",
      (ct_data['BIKE_COST'] > 0).sum())

print("\nBike cost summary:")
print(ct_data['BIKE_COST'].describe())

# Remove invalid values
ct_data = ct_data[
    (ct_data['BIKE_COST'] > 0) &
    (ct_data['OCC_HOUR'].between(0, 23))
].copy()

# Log transformation to reduce the effect of extreme bike prices
ct_data['LOG_BIKE_COST'] = np.log1p(
    ct_data['BIKE_COST']
)

# Cyclical encoding for occurrence hour
ct_data['HOUR_SIN'] = np.sin(
    2 * np.pi * ct_data['OCC_HOUR'] / 24
)

ct_data['HOUR_COS'] = np.cos(
    2 * np.pi * ct_data['OCC_HOUR'] / 24
)

# Select transformed clustering features
ct_X = ct_data[
    ['LOG_BIKE_COST', 'HOUR_SIN', 'HOUR_COS']
]

# Min-Max Normalization
ct_scaler = MinMaxScaler()
ct_X_scaled = ct_scaler.fit_transform(ct_X)

# Evaluate different K values
ct_k_results = []

for k in range(1, 11):

    km = KMeans(
        n_clusters=k,
        random_state=99,
        n_init=10
    )

    labels = km.fit_predict(ct_X_scaled)

    j_score = km.inertia_

    if k >= 2:
        sil_score = silhouette_score(
            ct_X_scaled,
            labels,
            sample_size=min(5000, len(ct_data)),
            random_state=99
        )
    else:
        sil_score = np.nan

    ct_k_results.append([
        k,
        j_score,
        sil_score
    ])

ct_k_table = pd.DataFrame(
    ct_k_results,
    columns=['K', 'J-score', 'Silhouette Score']
)

print("\n--- Cost / Time Clustering: K Evaluation ---")
print(ct_k_table.to_string(index=False))


# Select K based on highest Silhouette Score
best_ct_k = int(
    ct_k_table.loc[
        ct_k_table['Silhouette Score'].idxmax(),
        'K'
    ]
)

print("\nSelected Cost / Time K:", best_ct_k)


# Cost / Time Elbow Method
plt.figure(figsize=(8, 5))

plt.plot(
    ct_k_table['K'],
    ct_k_table['J-score'],
    marker='o'
)

plt.xlabel('Number of Clusters (K)')
plt.ylabel('J-score (Inertia)')
plt.title('Cost / Time Clustering: Elbow Method')
plt.xticks(range(1, 11))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# Cost / Time Silhouette Analysis
plt.figure(figsize=(8, 5))

plt.plot(
    ct_k_table['K'],
    ct_k_table['Silhouette Score'],
    marker='o',
    color='teal'
)

plt.axvline(
    x=best_ct_k,
    color='gray',
    linestyle='--',
    label=f'Selected K = {best_ct_k}'
)

plt.xlabel('Number of Clusters (K)')
plt.ylabel('Silhouette Score')
plt.title('Cost / Time Clustering: Silhouette Analysis')
plt.xticks(range(2, 11))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# Train final Cost / Time K-Means model
ct_kmeans = KMeans(
    n_clusters=best_ct_k,
    random_state=99,
    n_init=10
)

ct_data['Cluster'] = ct_kmeans.fit_predict(
    ct_X_scaled
)

# Cost / Time cluster summary
ct_summary = ct_data.groupby('Cluster').agg(
    Total_Cases=('IS_RECOVERED', 'size'),
    Recovered_Cases=('IS_RECOVERED', 'sum'),
    Mean_Bike_Cost=('BIKE_COST', 'mean'),
    Median_Bike_Cost=('BIKE_COST', 'median'),
    Recovery_Rate=('IS_RECOVERED', 'mean')
)

ct_summary['Recovery_Rate'] *= 100

print("\n--- Section 9.2: Cost / Time Clustering ---")
print("Number of records:", len(ct_data))
print("Selected K:", best_ct_k)
print("J-score:", ct_kmeans.inertia_)

print("\nCost / Time Cluster Summary:")
print(ct_summary.round(4).to_string())


# Convert cluster centers back to interpretable values
ct_centers = ct_scaler.inverse_transform(
    ct_kmeans.cluster_centers_
)

center_cost = np.expm1(ct_centers[:, 0])

center_hour = (
    np.arctan2(
        ct_centers[:, 1],
        ct_centers[:, 2]
    ) * 24 / (2 * np.pi)
) % 24

ct_centers_df = pd.DataFrame({
    'Cluster': range(best_ct_k),
    'Representative_Bike_Cost': center_cost,
    'Representative_Hour': center_hour
})

print("\nCost / Time Cluster Centers:")
print(ct_centers_df.round(2).to_string(index=False))


# Cost / Time cluster visualization
plt.figure(figsize=(10, 7))

sns.scatterplot(
    data=ct_data,
    x='OCC_HOUR',
    y='BIKE_COST',
    hue='Cluster',
    palette='Set2',
    s=12,
    alpha=0.5
)

plt.scatter(
    center_hour,
    center_cost,
    marker='X',
    s=180,
    color='black',
    label='Cluster Centers'
)

plt.yscale('symlog', linthresh=100)

plt.title(
    f'Toronto Bike Cases: Cost / Time Case Types (K={best_ct_k})'
)

plt.xlabel('Occurrence Hour')
plt.ylabel('Bike Cost (CAD, Symmetric Log Scale)')
plt.xticks(range(0, 24, 2))
plt.legend(title='Cluster')
plt.tight_layout()
plt.show()