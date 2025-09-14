# ============================================
# Assignment: Data Analysis & Visualization with Pandas and Matplotlib
# Dataset: Iris Dataset
# ============================================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# ---------------------------
# Task 1: Load and Explore Dataset
# ---------------------------

try:
    # Load Iris dataset
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)

    # Display first 5 rows
    print("First 5 rows of dataset:")
    print(df.head())

    # Dataset info
    print("\nDataset Info:")
    print(df.info())

    # Missing values
    print("\nMissing values per column:")
    print(df.isnull().sum())

    # Clean dataset (fill missing if any)
    df = df.fillna(df.mean(numeric_only=True))

except Exception as e:
    print("Error loading dataset:", e)


# ---------------------------
# Task 2: Basic Data Analysis
# ---------------------------

# Summary statistics
print("\nSummary Statistics:")
print(df.describe())

# Group by species and com
