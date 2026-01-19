# ==============================
# 1. IMPORT LIBRARIES
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error


# ==============================
# 2. LOAD DATA
# ==============================
df = pd.read_csv("liquor_sales.csv")

# ==============================
# 3. DATA PREPROCESSING
# ==============================
df['date'] = pd.to_datetime(df['date'])
df.drop_duplicates(inplace=True)
df.fillna(0, inplace=True)

Feature Engineering
df['revenue'] = df['sale_price'] * df['quantity']
df['cost'] = df['cost_price'] * df['quantity']
df['profit'] = df['revenue'] - df['cost']
df['margin_pct'] = (df['profit'] / df['revenue']) * 100

# ==============================
# 4. EXPLORATORY DATA ANALYSIS
# ==============================
print("\nTop Categories by Revenue:")
print(df.groupby('category')['revenue'].sum().sort_values(ascending=False))

print("\nTop Cities by Profit:")
print(df.groupby('city')['profit'].sum().sort_values(ascending=False))

# ==============================
# 5. PROFITABILITY ANALYSIS
# ==============================
brand_analysis = (
    df.groupby('brand')
    .agg(
        total_revenue=('revenue', 'sum'),
        total_profit=('profit', 'sum'),
        avg_margin=('margin_pct', 'mean')
    )
    .sort_values(by='total_profit', ascending=False)
)

high_margin_brands = brand_analysis[brand_analysis['avg_margin'] > 25]
print("\nHigh Margin Brands:")
print(high_margin_brands.head())

# ==============================
# 6. INVENTORY OPTIMIZATION (ABC)
# ==============================
brand_analysis['cum_revenue_pct'] = (
    brand_analysis['total_revenue'].cumsum() /
    brand_analysis['total_revenue'].sum()
)

def abc_class(x):
    if x <= 0.7:
        return 'A'
    elif x <= 0.9:
        return 'B'
    else:
        return 'C'

brand_analysis['inventory_class'] = brand_analysis['cum_revenue_pct'].apply(abc_class)

print("\nInventory Classification:")
print(brand_analysis['inventory_class'].value_counts())

# ==============================
# 7. TIME SERIES FORECASTING
# ==============================
store_id = df['store_id'].iloc[0]
product_id = df['product_id'].iloc[0]

ts = (
    df[(df.store_id == store_id) & (df.product_id == product_id)]
    .set_index('date')
    .resample('M')['quantity']
    .sum()
)

if len(ts) >= 24:
    ts_model = ExponentialSmoothing(
        ts,
        trend='add',
        seasonal='add',
        seasonal_periods=12
    ).fit()

    ts_forecast = ts_model.forecast(6)
    print("\nTime Series Forecast (Next 6 Months):")
    print(ts_forecast)

# ==============================
# 8. MACHINE LEARNING FORECAST
# ==============================
df['month'] = df['date'].dt.month
df['year'] = df['date'].dt.year

X = df[['store_id', 'product_id', 'month', 'year']]
y = df['quantity']

ml_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)
ml_model.fit(X, y)

predictions = ml_model.predict(X)
mape = mean_absolute_percentage_error(y, predictions)

print(f"\nML Forecast MAPE: {round(mape*100, 2)}%")

# ==============================
# 9. SAVE OUTPUT FOR BI
# ==============================
brand_analysis.to_csv("brand_profitability_inventory.csv")
df.to_csv("processed_liquor_sales.csv", index=False)

print("\nPipeline completed successfully.")
