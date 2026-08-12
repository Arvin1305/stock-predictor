# 🇮🇳 Indian Stock Market Predictor & Automated Watchlist Monitor

An end-to-end Machine Learning quantitative system that predicts next-day stock price directional movements (Hike vs. Drop) for Indian equities (NSE/BSE) using XGBoost. Features an interactive **Streamlit Dashboard** and a **24/7 Automated Telegram Alert Service**.

---

## 🌟 Key Features

* **ML Directional Forecasting:** Uses an XGBoost Classifier trained on technical indicators (`RSI_14`, `SMA_20`, `SMA_50`, and lagged returns) to forecast price movements.
* **Streamlit Interactive UI:** Interactive Candlestick charts, probability metrics, and customized stock analysis tailored for Groww/NSE tickers.
* **24/7 Continuous Watchlist Monitor:** Background daemon (`monitor.py`) scanning multi-stock watchlists at user-defined intervals (e.g., every 15–30 minutes).
* **Automated Telegram Notifications:** Instant push alerts sent to your phone when a watchlist stock enters a weak/drop probability zone.
* **Environment Security:** Fully masked API token handling via `.env` and `st.secrets` to prevent credential exposure.

---

## 📁 Repository Structure

```text
├── app.py                 # Streamlit web dashboard interface
├── monitor.py             # 24/7 background continuous monitoring script
├── requirements.txt       # Project dependencies
├── .env.example           # Template for environment variables
├── .gitignore             # Excludes sensitive tokens and virtual environments
└── README.md              # Project documentation
