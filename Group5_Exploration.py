# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Step 1: Data Exploration
@author: Group 5
@auther: Po-Kai Chao
@auther: Chia Chun Chen
@auther: Ruifeng Jin
@auther: (huiyu) Diana Ren
@auther: Xinya Tang
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set folder path and file name
path = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
filename = "Bicycle_Thefts_Open_Data_-8919999175893776292.csv"
fullpath = os.path.join(path, filename)


#%% Load and Describe Data Elements
df = pd.read_csv(fullpath)

# Check first 5 rows and dataset shape (rows, columns)
print(df.head(5))
print("Dataset shape:", df.shape)

# Check all column names and data types
print(df.columns.values)
print(df.dtypes)

# Check target variable 'STATUS' counts and percentage
print("\nTarget variable (STATUS) counts:")
print(df['STATUS'].value_counts())
print("\nTarget variable (STATUS) percentage:")
print(df['STATUS'].value_counts(normalize=True) * 100)


#%% Statistical Assessments (Means, Ranges, Correlations)
# Summary statistics for numeric columns (mean, std, min, max, quartiles)
summary_stats = df.describe()
print(summary_stats)

# Check specific statistics for BIKE_COST and BIKE_SPEED
print("Mean bike cost:", df['BIKE_COST'].mean())
print("Median bike cost:", df['BIKE_COST'].median())
print("Max bike cost:", df['BIKE_COST'].max())
print("Mean bike speed:", df['BIKE_SPEED'].mean())
print("Median bike speed:", df['BIKE_SPEED'].median())

# Calculate correlation matrix for numeric columns
numeric_df = df.select_dtypes(include=[np.number])
corr_matrix = numeric_df.corr()
print("\nCorrelation Matrix:")
print(corr_matrix)


#%% Missing Data Evaluations
# Count missing values in each column
missing_count = df.isnull().sum()

# Calculate missing percentage
missing_percent = (df.isnull().sum() / len(df)) * 100

# Put count and percentage into one table and show only columns with missing values
missing_table = pd.DataFrame({
    'Missing Count': missing_count,
    'Missing Percentage (%)': missing_percent
})
print("\nColumns with missing values:")
print(missing_table[missing_table['Missing Count'] > 0])


#%% Graphs and Visualizations (Run each plot or all together)

# Plot 1: Target Variable Distribution (Shows imbalanced classes)
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='STATUS')
plt.title('Distribution of Bike Status (Target Variable)')
plt.xlabel('Status')
plt.ylabel('Count')
plt.show()

# Plot 2: Missing Values Bar Chart
plt.figure(figsize=(8, 4))
missing_cols = missing_count[missing_count > 0]
missing_cols.plot(kind='bar', color='salmon')
plt.title('Number of Missing Values by Column')
plt.xlabel('Columns')
plt.ylabel('Missing Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Plot 3: Histogram of Theft Occurrence Hour (When do thefts happen?)
plt.figure(figsize=(8, 4))
plt.hist(df['OCC_HOUR'], bins=24, color='skyblue', edgecolor='black')
plt.title('Frequency of Bike Thefts by Hour of Day')
plt.xlabel('Hour of Day (0 - 23)')
plt.ylabel('Frequency')
plt.show()

# Plot 4: Boxplot of Bike Cost
plt.figure(figsize=(6, 4))
sns.boxplot(x=df['BIKE_COST'])
plt.title('Box Plot of Bike Cost')
plt.xlabel('Bike Cost ($)')
plt.show()

# Plot 5: Bike Thefts by Premises Type and Status
plt.figure(figsize=(10, 5))
sns.countplot(data=df, x='PREMISES_TYPE', hue='STATUS')
plt.title('Bike Thefts by Premises Type and Status')
plt.xlabel('Premises Type')
plt.ylabel('Count')
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# Plot 6: Correlation Heatmap for Numeric Features
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation Heatmap of Numeric Features')
plt.tight_layout()
plt.show()