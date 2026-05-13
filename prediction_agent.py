import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Attention, Dropout, Flatten
from tensorflow.keras.optimizers import Adam


class PredictionAgent:

    def __init__(self):
        self.file = "aapl_last30days.csv"

    # Load Data
    def load_data(self):
        data = pd.read_csv(self.file)

        close_prices = pd.to_numeric(
            data["Close"],
            errors="coerce"
        ).dropna().values.reshape(-1, 1)

        return close_prices

    # Preprocess
    def preprocess(self, data):

        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled = scaler.fit_transform(data)

        X = []
        y = []

        for i in range(5, len(scaled)):
            X.append(scaled[i-5:i])
            y.append(scaled[i])

        X = np.array(X)
        y = np.array(y)

        return X, y, scaler

    # Model
    def build_model(self, input_shape):

        inputs = Input(shape=input_shape)

        x = LSTM(64, return_sequences=True)(inputs)
        x = Dropout(0.2)(x)

        att = Attention()([x, x])

        flat = Flatten()(att)

        dense = Dense(32, activation="relu")(flat)

        output = Dense(1)(dense)

        model = Model(inputs=inputs, outputs=output)

        model.compile(
            optimizer=Adam(0.001),
            loss="mse"
        )

        return model

    # Run Agent
    def run(self):

        print("Loading data...")

        data = self.load_data()

        X, y, scaler = self.preprocess(data)

        print("Building model...")

        model = self.build_model((X.shape[1], X.shape[2]))

        print("Training model...")

        model.fit(
            X,
            y,
            epochs=100,
            batch_size=4,
            verbose=1
        )

        # Predictions
        pred = model.predict(X)

        pred = scaler.inverse_transform(pred)
        actual = scaler.inverse_transform(y)

        # Metrics
        rmse = np.sqrt(mean_squared_error(actual, pred))
        mae = mean_absolute_error(actual, pred)
        r2 = r2_score(actual, pred)

        print("\nModel Results")
        print("RMSE :", round(rmse, 2))
        print("MAE  :", round(mae, 2))
        print("R2   :", round(r2, 2))

        # Graph
        plt.figure(figsize=(10,5))
        plt.plot(actual, label="Actual")
        plt.plot(pred, label="Predicted")
        plt.title("AAPL Price Prediction")
        plt.xlabel("Days")
        plt.ylabel("Price")
        plt.legend()
        plt.savefig("prediction_graph.png")
        print("Graph Saved Successfully")

        # Future Price
        last_5 = data[-5:]
        last_5 = scaler.transform(last_5)

        test = np.array([last_5])

        future = model.predict(test)

        next_price = scaler.inverse_transform(future)

        print("\nNext Day Price Prediction:")
        print(round(next_price[0][0], 2))


# Main
if __name__ == "__main__":
    agent = PredictionAgent()
    agent.run()