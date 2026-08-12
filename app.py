import os
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
from xgboost import XGBClassifier
from datetime import datetime
from dotenv import load_dotenv

# --- SECURE CREDENTIAL LOADING ---
load_dotenv()

# Safely check Streamlit secrets without crashing if secrets.toml is missing
BOT_TOKEN = ""
try:
    if "TELEGRAM_BOT_TOKEN" in st.secrets:
        BOT_TOKEN = st.secrets["TELEGRAM_BOT_TOKEN"]
except Exception:
    pass

# Fallback to local .env file if secrets.toml wasn't found
if not BOT_TOKEN:
    BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")

CHAT_ID = "1078261408"

# Page Configuration
st.set_page_config(page_title="Groww Stock Predictor", layout="wide")

st.title("🇮🇳 Groww Indian Stock Hike & Drop Predictor")
st.write("Real-time stock movement prediction with automatic, masked Telegram alerts.")

# Initialize session state for tracking sent alerts (prevents spamming)
if "sent_alerts" not in st.session_state:
    st.session_state.sent_alerts = set()

# Helper function to dispatch Telegram alerts using masked BOT_TOKEN
def send_telegram_alert(message):
    if not BOT_TOKEN:
        st.error("Telegram Bot Token is missing! Configure it in your .env or secrets.toml file.")
        return False
    
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": message, "parse_mode": "Markdown"}
    try:
        response = requests.post(url, json=payload)
        return response.status_code == 200
    except Exception as e:
        return False

# Popular Groww Stocks (NSE)
GROWW_STOCKS = {
    "Reliance Industries": "RELIANCE.NS",
    "Tata Motors": "TATAMOTORS.NS",
    "Infosys": "INFY.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "TCS": "TCS.NS",
    "State Bank of India (SBI)": "SBIN.NS",
    "ITC": "ITC.NS",
    "Custom Ticker Entry": "CUSTOM"
}

# Sidebar Settings
st.sidebar.header("Groww Market Settings")
selected_option = st.sidebar.selectbox("Select Stock", list(GROWW_STOCKS.keys()))

if GROWW_STOCKS[selected_option] == "CUSTOM":
    ticker_input = st.sidebar.text_input("Enter NSE Ticker Symbol (e.g., ZOMATO.NS)", value="ZOMATO.NS").upper()
    ticker = ticker_input if ticker_input.endswith(".NS") or ticker_input.endswith(".BO") else f"{ticker_input}.NS"
else:
    ticker = GROWW_STOCKS[selected_option]

threshold = st.sidebar.slider("Buy Signal Threshold", 0.40, 0.60, 0.48, 0.01)

st.sidebar.markdown("---")
st.sidebar.header("📱 Telegram Status")
auto_alert_enabled = st.sidebar.toggle("Enable Automatic Phone Alerts", value=True)

# Display Token Security Status in Sidebar
if BOT_TOKEN:
    st.sidebar.success("🔒 Bot Token loaded securely!")
else:
    st.sidebar.warning("⚠️ No TELEGRAM_BOT_TOKEN detected in environment.")

# Data Pipeline & Model Training
@st.cache_data(ttl=3600)
def load_and_predict(ticker, threshold):
    # Use Ticker object history instead of yf.download
    tk = yf.Ticker(ticker)
    df = tk.history(period="5y", interval="1d")
    
    if df.empty or len(df) < 100:
        return None, None, None
        
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].astype(float)

    # Relative Feature Indicators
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

    # Train Model
    model = XGBClassifier(n_estimators=150, learning_rate=0.03, max_depth=2, random_state=42)
    model.fit(X, y)

    latest_features = df[feature_cols].iloc[[-1]]
    prob_up = model.predict_proba(latest_features)[0][1]
    prediction = "BUY / HIKE EXPECTED 🟢" if prob_up >= threshold else "HOLD/SELL / DROP EXPECTED 🔴"
    
    return df, prob_up, prediction

# Dashboard Rendering
try:
    df, prob_up, prediction = load_and_predict(ticker, threshold)

    if df is None:
        st.error(f"Could not fetch data for symbol '{ticker}'. Make sure it exists on NSE/BSE.")
    else:
        st.subheader(f"Analysis for Symbol: `{ticker}`")
        col1, col2, col3 = st.columns(3)
        latest_price = df['Close'].iloc[-1]
        
        col1.metric("Latest Closing Price", f"₹{latest_price:.2f}")
        col2.metric("Probability of Increase", f"{prob_up * 100:.1f}%")
        col3.metric("Tomorrow's Prediction", prediction)

        st.markdown("---")

        # Create a unique key per stock per day
        today_str = datetime.now().strftime("%Y-%m-%d")
        alert_key = f"{ticker}_{today_str}"

        # AUTOMATIC ALERT EXECUTION
        if prob_up < threshold:
            st.warning(f"⚠️ Model indicates potential drop / weak price action for `{ticker}`.")

            if auto_alert_enabled and BOT_TOKEN:
                if alert_key not in st.session_state.sent_alerts:
                    msg = (
                        f"🚨 *AUTOMATIC LOW PRICE ALERT*\n\n"
                        f"📌 *Stock:* `{ticker}`\n"
                        f"💰 *Current Price:* ₹{latest_price:.2f}\n"
                        f"📉 *Hike Probability:* {prob_up * 100:.1f}%\n"
                        f"⚠️ Model predicts a drop or weak performance tomorrow."
                    )
                    success = send_telegram_alert(msg)
                    if success:
                        st.session_state.sent_alerts.add(alert_key)
                        st.success("📲 Automatic alert sent securely to your Telegram!")
                    else:
                        st.error("Failed to send alert via Telegram.")
                else:
                    st.info("ℹ️ Today's alert for this stock has already been dispatched to your phone.")
        else:
            st.info(f"✅ `{ticker}` shows strong/upward momentum.")

        # Price Candlestick Chart
        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=df.index[-120:],
            open=df['Open'][-120:],
            high=df['High'][-120:],
            low=df['Low'][-120:],
            close=df['Close'][-120:],
            name="Price (INR)"
        ))
        fig.update_layout(
            title=f"{ticker} Recent Daily Price Movement (INR ₹)",
            yaxis_title="Price (₹)",
            template="plotly_dark",
            xaxis_rangeslider_visible=False
        )
        st.plotly_chart(fig, use_container_width=True)

except Exception as e:
    st.error(f"Error executing dashboard: {e}")