import pandas as pd
from sklearn.linear_model import LinearRegression

# Sample Dataset
data = {
    "Age": [19, 25, 30, 35, 40, 45, 50],
    "BMI": [27.9, 22.5, 30.1, 28.4, 26.2, 31.5, 29.0],
    "Children": [0, 1, 2, 1, 3, 2, 4],
    "Smoker": [1, 0, 0, 1, 0, 1, 1],
    "Charges": [16884, 3200, 4500, 22000, 8000, 27000, 35000]
}

df = pd.DataFrame(data)

# Features and Target
X = df[["Age", "BMI", "Children", "Smoker"]]
y = df["Charges"]

# Model Training
model = LinearRegression()
model.fit(X, y)

# Prediction
pred = model.predict([[28, 24.5, 1, 0]])

print("Predicted Insurance Cost:", round(pred[0], 2))