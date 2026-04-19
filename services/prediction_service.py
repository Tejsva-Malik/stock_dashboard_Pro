import numpy as np
from sklearn.linear_model import LinearRegression

def predict_prices(df):
    df = df.dropna()

    df["Days"] = np.arange(len(df))

    X = df[["Days"]]
    y = df["Close"]

    model = LinearRegression()
    model.fit(X, y)

    # Predict next 5 days
    future_days = np.arange(len(df), len(df) + 5).reshape(-1, 1)
    predictions = model.predict(future_days)

    return predictions, model.predict(X)