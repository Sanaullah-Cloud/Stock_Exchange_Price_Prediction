import yfinance as yf
import pandas as pd
import sqlite3
from datetime import datetime


class DataAgent:

    def __init__(self):
        self.stock_symbol = "AAPL"
        self.csv_file = "aapl_last30days.csv"
        self.db_file = "stock_memory.db"

    def fetch_data(self):
        print("Fetching AAPL stock data...")

        data = yf.download(self.stock_symbol, period="30d", interval="1d")

        data.reset_index(inplace=True)

        print("Data fetched successfully.")
        return data

    def save_csv(self, data):
        data.to_csv(self.csv_file, index=False)
        print("CSV file saved:", self.csv_file)

    def save_database(self, data):
        conn = sqlite3.connect(self.db_file)

        data.to_sql("AAPL_DATA", conn, if_exists="replace", index=False)

        conn.commit()
        conn.close()

        print("Database saved:", self.db_file)

    def run(self):
        data = self.fetch_data()
        self.save_csv(data)
        self.save_database(data)

        print("\nLast 5 Rows:")
        print(data.tail())


if __name__ == "__main__":
    agent = DataAgent()
    agent.run()