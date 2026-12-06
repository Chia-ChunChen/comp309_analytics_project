# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Unsupervised Learning: K-Means Clustering (Appendix B)
@author: Xinya Tang (Group 5)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import silhouette_score


# =========================================================
# Load Dataset & Apply Group 5 Cleaning Rules
# =========================================================
if '__file__' in globals():
    path = os.path.dirname(os.path.abspath(__file__))
else:
    path = os.getcwd()

filename = "Bicycle_Thefts_Open_Data_-8919999175893776292.csv"
fullpath = os.path.join(path, filename)

df = pd.read_csv(fullpath)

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


#%% =========================================================
# 9. Unsupervised Learning - K-Means Clustering
# Appendix B - Xinya Tang
# =========================================================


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
