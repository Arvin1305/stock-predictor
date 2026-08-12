import os
import time
import requests
import pandas as pd
import numpy as np
import yfinance as yf
from xgboost import XGBClassifier
from dotenv import load_dotenv

# Load secret token securely
load_dotenv()
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = "1078261408"

# -------------------------------------------------------------
# CUSTOMIZABLE USER CONFIGURATION
# -------------------------------------------------------------
# 1. Add/remove any stocks from your personal watchlist here
MY_WATCHLIST = [
    "RELIANCE.NS",
    "TATAMOTORS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "SBIN.NS",
    "ZOMATO.NS",
    "ITC.NS"
]

# 2. Set interval in minutes (e.g., 15, 30, 60 minutes)
CHECK_INTERVAL_MINUTES = 30

# 3. Model sensitivity threshold (probabilities below this trigger a drop alert)
DROP_THRESHOLD = 0.48
# -------------------------------------------------------------

def send_telegram_alert(message):
    """Dispatches a notification via Telegram."""
    if not BOT_TOKEN:
        print(" Error: TELEGRAM_BOT_TOKEN not found in .env file!")
        return False
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": message, "parse_mode": "Markdown"}
    try:
        res = requests.post(url, json=payload)
        return res.status_code == 200
    except Exception as e:
        print(f"Network error sending Telegram message: {e}")
        return False

def analyze_stock(ticker):
    """Fetches stock data safely, trains XGBoost model, and returns prediction."""
    try:
        # Fetch using Ticker object to bypass endpoint 404 glitches
        tk = yf.Ticker(ticker)
        df = tk.history(period="5y", interval="1d")
        
        if df.empty or len(df) < 100:
            print(f"⚠️ Warning: Insufficient or empty data for {ticker}")
            return None

        # Standardize DataFrame columns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']].astype(float)

        # Technical Indicators
        df['Daily_Return'] = df['Close'].pct_change()
        df['Return_Lag1'] = df['Daily_Return'].shift(1)
        df['Return_Lag2'] = df['Daily_Return'].shift(2)
        df['Return_Lag5'] = df['Daily_Return'].shift(5)

        df['Dist_SMA20'] = (df['Close'] - df['Close'].rolling(20).mean()) / df['Close'].rolling(20).mean()
        df['Dist_SMA50'] = (df['Close'] - df['Close'].rolling(50).mean()) / df['Close'].rolling(50).mean()

        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        df['RSI_14'] = 100 - (100 / (1 + rs))

        df['Future_Close'] = df['Close'].shift(-1)
        df['Target_Direction'] = np.where(df['Future_Close'] > df['Close'], 1, 0)
        
        clean_df = df.dropna().copy()
        feature_cols = ['Daily_Return', 'Return_Lag1', 'Return_Lag2', 'Return_Lag5', 'Dist_SMA20', 'Dist_SMA50', 'RSI_14']
        
        X = clean_df[feature_cols]
        y = clean_df['Target_Direction']

        model = XGBClassifier(n_estimators=150, learning_rate=0.03, max_depth=2, random_state=42)
        model.fit(X, y)

        latest_features = df[feature_cols].iloc[[-1]]
        prob_up = model.predict_proba(latest_features)[0][1]
        latest_price = df['Close'].iloc[-1]

        return {"ticker": ticker, "price": latest_price, "prob_up": prob_up}
        
    except Exception as e:
        print(f"Error evaluating {ticker}: {e}")
        return None

def run_watchlist_scan():
    """Scans all stocks in the watchlist and dispatches alerts for low signals."""
    print(f"\n--- Starting Scan for Watchlist ({len(MY_WATCHLIST)} stocks) ---")
    
    for ticker in MY_WATCHLIST:
        result = analyze_stock(ticker)
        if not result:
            continue

        price = result["price"]
        prob = result["prob_up"]

        print(f"[{ticker}] Price: ₹{price:.2f} | Increase Prob: {prob*100:.1f}%")

        if prob < DROP_THRESHOLD:
            msg = (
                f"🚨 *AUTOMATIC WATCHLIST ALERT*\n\n"
                f"📌 *Stock:* `{ticker}`\n"
                f"💰 *Current Price:* ₹{price:.2f}\n"
                f"📉 *Hike Probability:* {prob * 100:.1f}%\n"
                f"⚠️ Model predicts drop or weak momentum!"
            )
            if send_telegram_alert(msg):
                print(f" Alert sent to Telegram for {ticker}")
            else:
                print(f" Failed to send alert for {ticker}")

if __name__ == "__main__":
    print(f"🤖 Stock Watchlist Monitor Started!")
    print(f"Interval set to every {CHECK_INTERVAL_MINUTES} minutes.")
    
    # Send initial boot confirmation to Telegram
    send_telegram_alert(f"🤖 *Watchlist Monitoring Started*\nMonitoring {len(MY_WATCHLIST)} stocks every {CHECK_INTERVAL_MINUTES} minutes.")

    while True:
        run_watchlist_scan()
        print(f"Sleeping for {CHECK_INTERVAL_MINUTES} minutes...")
        time.sleep(CHECK_INTERVAL_MINUTES * 60)