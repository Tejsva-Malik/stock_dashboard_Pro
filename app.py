import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Advanced Stock Dashboard", layout="wide")

st.title("🚀 Advanced Stock Dashboard (ML + Indicators)")

# Sidebar
symbol = st.sidebar.text_input("Stock Symbol", "AAPL")
period = st.sidebar.selectbox("Period", ["3mo", "6mo", "1y"], index=1)

# =========================
# 📊 Fetch Data (FIXED)
# =========================
@st.cache_data
def get_data(symbol, period):
    df = yf.download(symbol, period=period)

    # 🔥 FIX: flatten columns if MultiIndex
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # 🔥 FIX: strip spaces
    df.columns = [col.strip() for col in df.columns]

    return df

data = get_data(symbol, period)

if data.empty:
    st.error("Invalid stock symbol ❌")
else:
    # =========================
    # 📊 Indicators
    # =========================
    data["MA20"] = data["Close"].rolling(20).mean()
    data["MA50"] = data["Close"].rolling(50).mean()

    delta = data["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    data["RSI"] = 100 - (100 / (1 + rs))

    data = data.dropna()

    # =========================
    # 📉 Candlestick Chart
    # =========================
    fig = go.Figure(data=[go.Candlestick(
        x=data.index,
        open=data['Open'],
        high=data['High'],
        low=data['Low'],
        close=data['Close']
    )])

    st.plotly_chart(fig, use_container_width=True)

    # =========================
    # 📊 Moving Averages
    # =========================
    st.subheader("📊 Moving Averages")
    st.line_chart(data[["Close", "MA20", "MA50"]])

    # =========================
    # 📉 RSI
    # =========================
    st.subheader("📉 RSI Indicator")
    st.line_chart(data["RSI"])

    # =========================
    # 🔮 ML Prediction
    # =========================
    st.subheader("🔮 Price Prediction (ML)")

    df_ml = data.copy()
    df_ml["Days"] = np.arange(len(df_ml))

    X = df_ml[["Days"]]
    y = df_ml["Close"]

    model = LinearRegression()
    model.fit(X, y)

    # Future prediction
    future_days = np.arange(len(df_ml), len(df_ml) + 5).reshape(-1, 1)
    predictions = model.predict(future_days)
    fitted = model.predict(X)

    fig2 = go.Figure()

    fig2.add_trace(go.Scatter(
        y=df_ml["Close"],
        mode='lines',
        name='Actual'
    ))

    fig2.add_trace(go.Scatter(
        y=fitted,
        mode='lines',
        name='Model Fit'
    ))

    future_index = list(range(len(df_ml), len(df_ml) + len(predictions)))

    fig2.add_trace(go.Scatter(
        x=future_index,
        y=predictions,
        mode='lines+markers',
        name='Prediction'
    ))

    st.plotly_chart(fig2, use_container_width=True)

    st.write(f"📌 Next Predicted Price: ${predictions[-1]:.2f}")

    # =========================
    # 📢 Smart Signal
    # =========================
    st.subheader("📢 Smart Trading Signal")

    rsi = data["RSI"].iloc[-1]
    ma20 = data["MA20"].iloc[-1]
    ma50 = data["MA50"].iloc[-1]

    if rsi < 30 and ma20 > ma50:
        signal = "STRONG BUY 🟢"
    elif rsi > 70 and ma20 < ma50:
        signal = "STRONG SELL 🔴"
    elif ma20 > ma50:
        signal = "BUY 📈"
    elif ma20 < ma50:
        signal = "SELL 📉"
    else:
        signal = "HOLD"

    st.success(signal)

    # =========================
    # 📊 Risk Metrics
    # =========================
    returns = data["Close"].pct_change().dropna()

    volatility = returns.std() * (252 ** 0.5)
    avg_return = returns.mean() * 252

    col1, col2 = st.columns(2)

    col1.metric("📈 Annual Return", f"{avg_return:.2f}")
    col2.metric("⚠ Volatility", f"{volatility:.2f}")