import streamlit as st
import pandas as pd
import numpy as np

from data_agent import DataAgent
from advisor_agent import AdvisorAgent
from prediction_agent import PredictionAgent


st.set_page_config(
    page_title="AI Stock Prediction",
    layout="wide"
)

st.title("📈 AI Stock Prediction System")
st.subheader("Apple Inc. (AAPL) - LSTM + Attention")

# Run Data Agent
data_agent = DataAgent()
data = data_agent.fetch_data()

# Show Data
st.write("### Last 5 Days Data")
st.dataframe(data.tail())

# Prediction Agent
pred = PredictionAgent()

prices = pred.load_data()
X, y, scaler = pred.preprocess(prices)

model = pred.build_model((X.shape[1], X.shape[2]))

with st.spinner("Training Model..."):
    model.fit(X, y, epochs=30, batch_size=4, verbose=0)

last_5 = prices[-5:]
last_5 = scaler.transform(last_5)

test = np.array([last_5])

future = model.predict(test, verbose=0)

predicted_price = scaler.inverse_transform(future)[0][0]

# Current Price
advisor = AdvisorAgent()

current_price = advisor.get_current_price()

decision = advisor.give_advice(
    current_price,
    predicted_price
)

# Metrics
col1, col2, col3 = st.columns(3)

col1.metric("Current Price", f"${round(current_price,2)}")
col2.metric("Predicted Price", f"${round(predicted_price,2)}")
col3.metric("Decision", decision)

# Graph
st.write("### Stock Closing Price Trend")

chart_data = pd.DataFrame(
    data["Close"]
)

st.line_chart(chart_data)

st.success("System Running Successfully")