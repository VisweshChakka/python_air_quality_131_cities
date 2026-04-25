import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_excel(r"D:\air_quality_131_cities.xlsx")

print("Columns:", df.columns)

df.columns = df.columns.str.strip()

print("First 5 rows:\n", df.head())
print("\nMissing Values:\n", df.isnull().sum())

df = df.fillna(df.mean(numeric_only=True))
df = df.drop_duplicates()

print("\nData Info:\n")
df.info()

print("\nStatistical Summary:\n", df.describe())

corr = df.corr(numeric_only=True)

plt.figure(figsize=(10,6))
plt.imshow(corr)
plt.colorbar()
plt.title("Correlation Heatmap")
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.show()

cols = df.select_dtypes(include=np.number).columns

if len(cols) >= 2:
    plt.scatter(df[cols[0]], df[cols[1]])
    plt.xlabel(cols[0])
    plt.ylabel(cols[1])
    plt.title("Scatter Plot")
    plt.show()

if 'City' in df.columns:
    group_col = 'City'
elif 'city' in df.columns:
    group_col = 'city'
elif 'City_Name' in df.columns:
    group_col = 'City_Name'
elif 'Station' in df.columns:
    group_col = 'Station'
else:
    group_col = df.columns[0]

target_col = 'AQI' if 'AQI' in df.columns else cols[-1]

top_cities = df.groupby(group_col)[target_col].mean().sort_values(ascending=False).head(10)

print("\nTop Polluted Locations:\n", top_cities)

plt.figure(figsize=(10,6))
top_cities.plot(kind='bar')
plt.title("Top Polluted Locations")
plt.xlabel(group_col)
plt.ylabel(target_col)
plt.xticks(rotation=45)
plt.show()

if 'Date' in df.columns:
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df['Year'] = df['Date'].dt.year
    year_trend = df.groupby('Year')[target_col].mean()

    print("\nYear-wise Trend:\n", year_trend)

    plt.figure(figsize=(10,6))
    year_trend.plot()
    plt.title("Year-wise Trend")
    plt.xlabel("Year")
    plt.ylabel(target_col)
    plt.grid()
    plt.show()

if 'State' in df.columns:
    state_aqi = df.groupby('State')[target_col].mean().sort_values(ascending=False)

    print("\nState-wise AQI:\n", state_aqi)

    plt.figure(figsize=(12,6))
    state_aqi.head(10).plot(kind='bar')
    plt.title("Top States")
    plt.xlabel("State")
    plt.ylabel(target_col)
    plt.xticks(rotation=45)
    plt.show()

print("\nFeature Significance Test (Pearson):")
for col in cols:
    if col != target_col:
        try:
            corr_val, p_val = stats.pearsonr(df[col], df[target_col])
            print(f"{col} -> Correlation: {corr_val:.3f}, P-value: {p_val:.5f}")
        except:
            pass

t_stat, p_value = stats.ttest_1samp(df[target_col], 100)

print("\nT-Test Results:")
print("T-statistic:", t_stat)
print("P-value:", p_value)

if p_value < 0.05:
    print("Reject Null Hypothesis")
else:
    print("Fail to Reject Null Hypothesis")

X = df[cols.drop(target_col)]
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

n = len(y_test)
p = X_test.shape[1]
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

print("\nModel Performance:")
print("MSE:", mse)
print("R2 Score:", r2)
print("Adjusted R2:", adj_r2)

print("\nSample Predictions:")
print(pd.DataFrame({
    "Actual": y_test.values[:10],
    "Predicted": y_pred[:10]
}))
