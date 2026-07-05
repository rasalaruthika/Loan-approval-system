import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import joblib

# Load data
data = pd.read_csv("loan_data.csv")

X = data[['income', 'age', 'loan_amount', 'credit_score', 'employment_years']]
y = data['approved']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "loan_model.pkl")

print("Model trained and saved!")