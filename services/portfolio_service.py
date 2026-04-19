import numpy as np

def calculate_returns(df):
    df["Returns"] = df["Close"].pct_change()
    return df

def calculate_risk(df):
    volatility = df["Returns"].std() * (252 ** 0.5)
    avg_return = df["Returns"].mean() * 252
    return avg_return, volatility