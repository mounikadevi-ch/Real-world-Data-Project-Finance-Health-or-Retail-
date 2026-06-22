# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load Dataset
df = pd.read_csv("retail_sales.csv")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# -----------------------------
# Data Cleaning
# -----------------------------
df['Date'] = pd.to_datetime(df['Date'])

print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------
# Exploratory Data Analysis
# -----------------------------

# Sales Trend
plt.figure(figsize=(10,5))
plt.plot(df['Date'], df['Sales'], marker='o')
plt.title("Sales Trend")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.grid(True)
plt.savefig("sales_trend.png")
plt.show()

# Category-wise Sales
category_sales = df.groupby('Category')['Sales'].sum()

plt.figure(figsize=(8,5))
category_sales.plot(kind='bar')
plt.title("Category-wise Total Sales")
plt.ylabel("Sales")
plt.savefig("category_sales.png")
plt.show()

# Correlation
numeric_df = df[['Sales', 'Customers']]

print("\nCorrelation Matrix:")
print(numeric_df.corr())

# -----------------------------
# Feature Engineering
# -----------------------------
df['Day'] = df['Date'].dt.day
df['Month'] = df['Date'].dt.month

# Convert Category to Numeric
df = pd.get_dummies(df, columns=['Category'], drop_first=True)

# Features and Target
X = df.drop(['Date', 'Sales'], axis=1)
y = df['Sales']

# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Model Training
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 2))

# -----------------------------
# Prediction Visualization
# -----------------------------
plt.figure(figsize=(8,5))
plt.plot(y_test.values, label='Actual Sales', marker='o')
plt.plot(y_pred, label='Predicted Sales', marker='s')
plt.title("Actual vs Predicted Sales")
plt.xlabel("Test Samples")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.savefig("prediction_results.png")
plt.show()

# -----------------------------
# Business Insights
# -----------------------------
print("\n===== BUSINESS INSIGHTS =====")
print("1. Identify best-performing category.")
print("2. Analyze customer impact on sales.")
print("3. Forecast future sales using ML.")
print("4. Support inventory planning.")
plt.savefig("sales_trend.png")
plt.close()
plt.savefig("category_sales.png")
plt.close()
plt.savefig("prediction_results.png")
plt.close()