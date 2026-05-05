import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

st.title("🌞 AI Solar Monitoring Dashboard")

# Generate data
np.random.seed(42)
hours = np.arange(6, 19)
days = 100

data = []

for day in range(days):
    for hour in hours:
        sunlight = max(0, np.sin((hour - 6) / 12 * np.pi))
        cloud_factor = np.random.uniform(0.5, 1.0)
        output = sunlight * cloud_factor * 5
        data.append([hour, sunlight, cloud_factor, output])

df = pd.DataFrame(data, columns=["hour", "sunlight", "cloud", "output"])

# Train model
X = df[["hour", "sunlight", "cloud"]]
y = df["output"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

# Fault detection
errors = abs(y_test - predictions)
threshold = 0.7
anomalies = errors > threshold

results = X_test.copy()
results["actual_output"] = y_test
results["predicted_output"] = predictions
results["error"] = errors
results["anomaly"] = anomalies

# Show data
st.subheader("📊 Sample Data")
st.write(results.head())

# Show anomalies
st.subheader("🚨 Detected Issues")
st.write(results[results["anomaly"] == True])

# Simple chart
st.subheader("📈 Actual vs Predicted")
st.line_chart(results[["actual_output", "predicted_output"]])
st.subheader("⚙️ Predict Solar Output")

# User inputs
hour = st.slider("Select Hour (6–18)", 6, 18, 12)
cloud = st.slider("Cloud Level (0.5 = cloudy, 1 = clear)", 0.5, 1.0, 0.8)

# Calculate sunlight (same logic as before)
sunlight = max(0, np.sin((hour - 6) / 12 * np.pi))

# Make prediction
input_data = [[hour, sunlight, cloud]]
predicted_output = model.predict(input_data)

st.write(f"🔋 Predicted Solar Output: {predicted_output[0]:.2f} kW")
st.subheader("🚨 Check System Health")

# User inputs actual output
actual_output = st.number_input("Enter Actual Solar Output (kW)", min_value=0.0, value=2.0)

# Calculate error
error = abs(actual_output - predicted_output[0])

# Threshold
threshold = 0.7

# Decision
if error > threshold:
    st.error(f"⚠️ Fault Detected! Difference = {error:.2f} kW")
else:
    st.success(f"✅ System Normal. Difference = {error:.2f} kW")