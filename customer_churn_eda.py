
# Customer Churn EDA Project

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("customer_churn.csv")

# Display First Five Rows
print(df.head())

# Dataset Information
print(df.info())

# Dataset Shape
print("Dataset Shape:", df.shape)

# Missing Values
print(df.isnull().sum())

# Duplicate Values
print("Duplicates:", df.duplicated().sum())

# Remove Duplicates
df = df.drop_duplicates()

# Convert TotalCharges into Numeric
if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

# Churn Count
print(df["Churn"].value_counts())

# Churn Percentage
print(df["Churn"].value_counts(normalize=True) * 100)

# Churn Distribution
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.show()

# Churn by Contract
if "Contract" in df.columns:
    sns.countplot(
        data=df, x="Contract", hue="Churn"
    )
    plt.title("Churn by Contract Type")
    plt.xticks(rotation=20)
    plt.show()

# Tenure Analysis
if "tenure" in df.columns:
    sns.histplot(
        data=df, x="tenure", hue="Churn"
    )
    plt.title("Tenure Distribution")
    plt.show()

# Monthly Charges Analysis
if "MonthlyCharges" in df.columns:
    sns.boxplot(
        data=df, x="Churn", y="MonthlyCharges"
    )
    plt.title("Monthly Charges vs Churn")
    plt.show()

# Save Cleaned Dataset
df.to_csv("customer_churn_cleaned.csv", index=False)

print("EDA Completed Successfully!")
