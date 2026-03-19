
# Import all libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.cluster import KMeans
import xgboost as xgb
import lightgbm as lgb

print("✅ All libraries imported successfully!")



# Load the dataset
# Option 1: If you downloaded from Kaggle
df = pd.read_csv('realtor-data.csv')

# Display basic information
print("="*80)
print("DATASET OVERVIEW")
print("="*80)
print(f"Dataset Shape: {df.shape}")
print(f"Total Records: {len(df):,}")
print(f"\nColumn Names and Types:")
print(df.dtypes)
print(f"\nFirst 5 rows:")
print(df.head())

# Missing values analysis
print("\n" + "="*80)
print("MISSING VALUES ANALYSIS")
print("="*80)
missing_data = pd.DataFrame({
    'Column': df.columns,
    'Missing_Count': df.isnull().sum(),
    'Missing_Percentage': (df.isnull().sum() / len(df) * 100).round(2)
})
missing_data = missing_data[missing_data['Missing_Count'] > 0].sort_values('Missing_Percentage', ascending=False)
print(missing_data)

# Basic statistics
print("\n" + "="*80)
print("STATISTICAL SUMMARY")
print("="*80)
print(df.describe())

# Check unique values
print("\n" + "="*80)
print("UNIQUE VALUES IN CATEGORICAL COLUMNS")
print("="*80)
print(f"Status categories: {df['status'].value_counts()}")
print(f"Number of unique states: {df['state'].nunique()}")
print(f"Number of unique cities: {df['city'].nunique()}")

