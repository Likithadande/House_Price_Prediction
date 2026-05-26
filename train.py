import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
data = pd.read_csv("dataset/housing.csv")

# Convert categorical data into numeric
data = pd.get_dummies(data, drop_first=True)

# Features
X = data.drop("S", axis=1)

# Target
y = data["S"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

print("Model Trained Successfully")

# Predictions
predictions = model.predict(X_test)

print("\nPredictions:")
print(predictions[:5])

# Mean Squared Error
mse = mean_squared_error(y_test, predictions)

print("\nMean Squared Error:", mse)

# R2 Score
r2 = r2_score(y_test, predictions)

print("\nR2 Score:", r2)

# Save model
pickle.dump(model, open("models/model.pkl", "wb"))

print("\nModel Saved Successfully")