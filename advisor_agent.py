import pandas as pd


class AdvisorAgent:

    def __init__(self):
        self.file = "aapl_last30days.csv"

    def get_current_price(self):
        data = pd.read_csv(self.file)

        current_price = pd.to_numeric(
            data["Close"],
            errors="coerce"
        ).dropna().iloc[-1]

        return float(current_price)

    def give_advice(self, current_price, predicted_price):

        if predicted_price > current_price + 1:
            return "BUY"

        elif predicted_price < current_price - 1:
            return "SELL"

        else:
            return "HOLD"

        def run(self):

            current_price = self.get_current_price()

            predicted_price = float(
                input("Enter Predicted Price: ")
            )

            decision = self.give_advice(
                current_price,
                predicted_price
            )

            print("\nCurrent Price:", round(current_price, 2))
            print("Predicted Price:", round(predicted_price, 2))
            print("Decision:", decision)


    if __name__ == "__main__":
        agent = AdvisorAgent()
        agent.run()