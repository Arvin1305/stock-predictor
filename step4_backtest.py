import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBClassifier

# 1. Load engineered data
df = pd.read_csv("engineered_stock_data.csv", index_col=0, parse_dates=True)

# 2. Re-create train/test splits
feature_cols = ['Close', 'Volume', 'SMA_20', 'SMA_50', 'Daily_Return', 'RSI_14']
X = df[feature_cols]
y = df['Target_Direction']

train_size = int(len(df) * 0.8)
X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

# Save test metadata for backtesting calculations
test_df = df.iloc[train_size:].copy()

# 3. Train Model
model = XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42)
model.fit(X_train, y_train)

# Predict probabilities and signals
test_df['Signal'] = model.predict(X_test)

# 4. Calculate Returns
# Market Return (Buy and Hold)
test_df['Market_Return'] = test_df['Daily_Return']

# Strategy Return: Trade only when signal is 1 (buy/hold), 0 means stay in cash
# We shift signal by 1 day because signal generated today applies to tomorrow's returns
test_df['Strategy_Return'] = test_df['Signal'].shift(1) * test_df['Market_Return']

# Cumulative Returns (starting from $1 baseline)
test_df['Cumulative_Market'] = (1 + test_df['Market_Return']).cumprod()
test_df['Cumulative_Strategy'] = (1 + test_df['Strategy_Return']).cumprod()

# Fill initial NaN from shifting
test_df.dropna(inplace=True)

# 5. Output Results
total_market_return = (test_df['Cumulative_Market'].iloc[-1] - 1) * 100
total_strategy_return = (test_df['Cumulative_Strategy'].iloc[-1] - 1) * 100

print("--- Backtest Results ---")
print(f"Buy & Hold Return:   {total_market_return:.2f}%")
print(f"Strategy Return:     {total_strategy_return:.2f}%")

# 6. Plot Portfolio Growth Comparison
plt.figure(figsize=(12, 6))
plt.plot(test_df.index, test_df['Cumulative_Market'], label='Buy & Hold AAPL', color='gray', linestyle='--')
plt.plot(test_df.index, test_df['Cumulative_Strategy'], label='XGBoost Strategy', color='green', linewidth=2)
plt.title("Backtest Comparison: Algorithmic Strategy vs. Buy & Hold")
plt.xlabel("Date")
plt.ylabel("Portfolio Multiplier (Starting at 1.0)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("backtest_performance.png")
print("\nPlot saved to 'backtest_performance.png'. Displaying chart...")
plt.show()