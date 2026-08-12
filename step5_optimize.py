import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBClassifier

# 1. Load data & engineer relative features (stationary features)
df = pd.read_csv("stock_data.csv", index_col=0, parse_dates=True)
if 'Close' not in df.columns:
    df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]

df = df.astype(float)

# Relative Indicators (better for tree models than raw prices)
df['Daily_Return'] = df['Close'].pct_change()
df['Return_Lag1'] = df['Daily_Return'].shift(1)
df['Return_Lag2'] = df['Daily_Return'].shift(2)
df['Return_Lag5'] = df['Daily_Return'].shift(5)

# Price distance from moving averages (pct terms)
df['Dist_SMA20'] = (df['Close'] - df['Close'].rolling(20).mean()) / df['Close'].rolling(20).mean()
df['Dist_SMA50'] = (df['Close'] - df['Close'].rolling(50).mean()) / df['Close'].rolling(50).mean()

# RSI
delta = df['Close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
rs = gain / loss
df['RSI_14'] = 100 - (100 / (1 + rs))

# Target: Tomorrow's price direction
df['Future_Close'] = df['Close'].shift(-1)
df['Target_Direction'] = np.where(df['Future_Close'] > df['Close'], 1, 0)

df.dropna(inplace=True)

# 2. Features & Split
feature_cols = ['Daily_Return', 'Return_Lag1', 'Return_Lag2', 'Return_Lag5', 'Dist_SMA20', 'Dist_SMA50', 'RSI_14']
X = df[feature_cols]
y = df['Target_Direction']

train_size = int(len(df) * 0.8)
X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
test_df = df.iloc[train_size:].copy()

# 3. Train Regularized XGBoost
model = XGBClassifier(
    n_estimators=150,
    learning_rate=0.03,
    max_depth=2,          # Shallow depth prevents overfitting
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model.fit(X_train, y_train)

# 4. Predict Probabilities (instead of hard binary predictions)
probs = model.predict_proba(X_test)[:, 1]

# Adjust threshold: Lower threshold to 0.48 to encourage entering uptrends
test_df['Signal'] = np.where(probs >= 0.48, 1, 0)

# 5. Backtest Calculations
test_df['Market_Return'] = test_df['Daily_Return']
test_df['Strategy_Return'] = test_df['Signal'].shift(1) * test_df['Market_Return']

test_df['Cumulative_Market'] = (1 + test_df['Market_Return']).cumprod()
test_df['Cumulative_Strategy'] = (1 + test_df['Strategy_Return']).cumprod()
test_df.dropna(inplace=True)

# Output
total_market_return = (test_df['Cumulative_Market'].iloc[-1] - 1) * 100
total_strategy_return = (test_df['Cumulative_Strategy'].iloc[-1] - 1) * 100

print("--- Optimized Backtest Results ---")
print(f"Buy & Hold Return:   {total_market_return:.2f}%")
print(f"Strategy Return:     {total_strategy_return:.2f}%")

# Plot
plt.figure(figsize=(12, 6))
plt.plot(test_df.index, test_df['Cumulative_Market'], label='Buy & Hold AAPL', color='gray', linestyle='--')
plt.plot(test_df.index, test_df['Cumulative_Strategy'], label='Optimized XGBoost Strategy', color='blue', linewidth=2)
plt.title("Optimized Backtest: Probability-Based Trading Strategy")
plt.xlabel("Date")
plt.ylabel("Portfolio Multiplier")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("optimized_backtest.png")
plt.show()