import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load engineered dataset
df = pd.read_csv("engineered_stock_data.csv", index_col=0, parse_dates=True)

# 2. Select Features (X) and Target (y)
feature_cols = ['Close', 'Volume', 'SMA_20', 'SMA_50', 'Daily_Return', 'RSI_14']
X = df[feature_cols]
y = df['Target_Direction']

# 3. Chronological Train-Test Split (80% Train, 20% Test)
train_size = int(len(df) * 0.8)
X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

print(f"Training set size: {len(X_train)} samples")
print(f"Testing set size:  {len(X_test)} samples\n")

# 4. Initialize & Train XGBoost Model
model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)

# 5. Make Predictions on Unseen Test Data
y_pred = model.predict(X_test)

# 6. Evaluate Model Performance
accuracy = accuracy_score(y_test, y_pred)
print("--- Model Evaluation ---")
print(f"Directional Accuracy: {accuracy * 100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# 7. Check Feature Importances
importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("Feature Importances:")
print(importances)