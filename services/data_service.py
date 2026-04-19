import yfinance as yf
import streamlit as st

@st.cache_data
def get_stock_data(symbol, period):
    return yf.download(symbol, period=period)