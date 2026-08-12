import yfinance as yf
import pandas as pd

# Define ticker symbol and date range
ticker = "AAPL"
start_date = "2019-01-01"
end_date = "2024-01-01"

print(f"Fetching data for {ticker}...")
df = yf.download(ticker, start=start_date, end=end_date)

# Clean multi-index columns if returned by newer yfinance versions
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

# Save to CSV for use in Step 2
df.to_csv("stock_data.csv")

print("\n--- Success! Data Preview ---")
print(df.head())
print(f"\nSaved {len(df)} rows of data to 'stock_data.csv'.")