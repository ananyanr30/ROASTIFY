# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------
# Step 1: Load Dataset (Sample CSV data)
# --------------------------------------
# You can replace this with your actual dataset
# Example CSV columns: Experience, Education_Level, Job_Role, Location, Salary

# Simulate a dataset
np.random.seed(0)
data = pd.DataFrame({
    'Experience': np.random.randint(0, 20, 100),
    'Education_Level': np.random.choice(['Bachelor', 'Master', 'PhD'], 100),
    'Job_Role': np.random.choice(['Analyst', 'Developer', 'Manager'], 100),
    'Location': np.random.choice(['Urban', 'Suburban', 'Rural'], 100),
    'Salary': np.random.randint(30000, 120000, 100)
})

# --------------------------------------
# Step 2: Data Preprocessing
# --------------------------------------
# Convert categorical variables to numeric using One-Hot Encoding
data_encoded = pd.get_dummies(data, columns=['Education_Level', 'Job_Role', 'Location'], drop_first=True)

# Features and Target
X = data_encoded.drop('Salary', axis=1)
y = data_encoded['Salary']

# --------------------------------------
# Step 3: Train-Test Split
# --------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --------------------------------------
# Step 4: Model Training
# --------------------------------------
# Train both Linear Regression and Random Forest for comparison
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# --------------------------------------
# Step 5: Model Evaluation
# --------------------------------------
def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    print(f"\n{name} Results:")
    print(f"MAE: ₹{mean_absolute_error(y_test, y_pred):,.2f}")
    print(f"RMSE: ₹{np.sqrt(mean_squared_error(y_test, y_pred)):,.2f}")
    print(f"R² Score: {r2_score(y_test, y_pred):.2f}")
    return y_pred

lr_predictions = evaluate_model("Linear Regression", lr_model, X_test, y_test)
rf_predictions = evaluate_model("Random Forest", rf_model, X_test, y_test)

# --------------------------------------
# Step 6: Visualization (Actual vs Predicted)
# --------------------------------------
plt.figure(figsize=(8, 6))
plt.scatter(y_test, rf_predictions, color='green', label='Random Forest', alpha=0.6)
plt.scatter(y_test, lr_predictions, color='blue', label='Linear Regression', alpha=0.6)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.xlabel('Actual Salary')
plt.ylabel('Predicted Salary')
plt.title('Actual vs Predicted Salary (ML Models)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
