import pandas as pd
import numpy as np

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

print(df.head())
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Inputs (features)
X = df[["hour", "sunlight", "cloud"]]

# Output (what we want to predict)
y = df["output"]

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Create the model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

print("Sample Predictions:")
print(predictions[:5])
import matplotlib.pyplot as plt

plt.scatter(y_test, predictions)
plt.xlabel("Actual Output")
plt.ylabel("Predicted Output")
plt.title("Actual vs Predicted Solar Output")
plt.show()

# Calculate error (difference between actual and predicted)
errors = abs(y_test - predictions)

# Define a threshold (tolerance level)
threshold = 0.5  # you can adjust this

# Detect anomalies
anomalies = errors > threshold

# Show some results
results = X_test.copy()
results["actual_output"] = y_test
results["predicted_output"] = predictions
results["error"] = errors
results["anomaly"] = anomalies

print(results.head(10))

# Show only anomalies
print("\nDetected Issues:")
print(results[results["anomaly"] == True])
import matplotlib.pyplot as plt

# Plot actual vs predicted
plt.figure()
plt.scatter(results["actual_output"], results["predicted_output"])
plt.xlabel("Actual Output")
plt.ylabel("Predicted Output")
plt.title("Actual vs Predicted Solar Output")
plt.show()


# Plot anomalies over time
plt.figure()
plt.plot(results["actual_output"].values, label="Actual Output")
plt.plot(results["predicted_output"].values, label="Predicted Output")

# Highlight anomalies
anomaly_points = results[results["anomaly"] == True]

plt.scatter(anomaly_points.index, anomaly_points["actual_output"], marker='x', label="Anomalies")

plt.legend()
plt.title("Solar Output with Detected Issues")
plt.show()