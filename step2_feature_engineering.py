import pandas as pd
import numpy as np

# 1. Load the data created in Step 1
df = pd.read_csv("stock_data.csv", index_col=0, parse_dates=True)

# Handle potential MultiIndex header issue from yfinance
if 'Close' not in df.columns:
    df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]

# Ensure numeric values
df = df.astype(float)

# 2. Engineer Technical Indicators
# Moving Averages
df['SMA_20'] = df['Close'].rolling(window=20).mean()
df['SMA_50'] = df['Close'].rolling(window=50).mean()

# Daily Percentage Return
df['Daily_Return'] = df['Close'].pct_change()

# Relative Strength Index (RSI 14)
delta = df['Close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
rs = gain / loss
df['RSI_14'] = 100 - (100 / (1 + rs))

# 3. Create the Target (What we want to predict)
# Shift Close price backwards by 1 to see TOMORROW'S closing price
df['Future_Close'] = df['Close'].shift(-1)

# Target: 1 if tomorrow's price is higher than today's, 0 if lower
df['Target_Direction'] = np.where(df['Future_Close'] > df['Close'], 1, 0)

# 4. Clean up NaN values created by rolling windows and shifting
df.dropna(inplace=True)

# 5. Save engineered dataset
df.to_csv("engineered_stock_data.csv")

print("--- Feature Engineering Complete ---")
print(f"Features created: {['SMA_20', 'SMA_50', 'Daily_Return', 'RSI_14']}")
print(f"Dataset shape after cleaning NaNs: {df.shape}")
print("\nFirst 5 rows preview:")
print(df[['Close', 'SMA_20', 'RSI_14', 'Target_Direction']].head())