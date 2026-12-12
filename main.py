import os
from pathlib import Path

# Limit temporary memory used by numerical libraries.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parent

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv(ROOT / "data" / "creditcard.csv", dtype={"Class": "int8"})

print("First 5 Transactions:")
print(df.head())

print("Dataset Shape:")
print(df.shape)

print("Column Names:")
print(df.columns)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nTransaction Distribution:")
print(df["Class"].value_counts())

print("\nFraud Percentage:")
fraud_percentage = df["Class"].mean() * 100
print(f"{fraud_percentage:.4f}%")

print("\nStatistical Summary:")
print(df["Amount"].describe())
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Class",
    hue="Class",
    palette=["green", "red"],
    legend=False
)

plt.title("Normal vs Fraud Transactions")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")
plt.xticks([0, 1], ["Normal", "Fraud"])

plt.show()
# Graph 2 - Transaction Amount Distribution

plt.figure(figsize=(10, 5))

sns.histplot(
    data=df,
    x="Amount",
    bins=50,
    binrange=(0, 1000),
    color="blue"
)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

plt.show()


# Graph 3 - Correlation Heatmap
# Paste your code from here

plt.figure(figsize=(12, 10))

correlation = df.corr()

sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()