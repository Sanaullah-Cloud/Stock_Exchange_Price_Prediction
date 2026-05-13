from data_agent import DataAgent
from prediction_agent import PredictionAgent
from advisor_agent import AdvisorAgent


def main():

    print("=================================")
    print(" AI Stock Prediction System ")
    print("=================================")

    # Step 1: Fetch latest data
    print("\n[1] Running Data Agent...")
    data_agent = DataAgent()
    data_agent.run()

    # Step 2: Predict next price
    print("\n[2] Running Prediction Agent...")
    pred_agent = PredictionAgent()

    data = pred_agent.load_data()
    X, y, scaler = pred_agent.preprocess(data)

    model = pred_agent.build_model((X.shape[1], X.shape[2]))

    model.fit(X, y, epochs=30, batch_size=4, verbose=0)

    last_5_days = data[-5:]
    last_5_days = scaler.transform(last_5_days)

    import numpy as np
    test_input = np.array([last_5_days])

    predicted = model.predict(test_input, verbose=0)

    predicted_price = scaler.inverse_transform(predicted)[0][0]

    print("Predicted Price:", round(predicted_price, 2))

    # Step 3: Decision
    print("\n[3] Running Advisor Agent...")

    advisor = AdvisorAgent()

    current_price = advisor.get_current_price()

    decision = advisor.give_advice(
        current_price,
        predicted_price
    )

    print("Current Price :", round(current_price, 2))
    print("Decision      :", decision)

    print("\nSystem Completed Successfully.")


if __name__ == "__main__":
    main()