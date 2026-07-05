from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model
model = joblib.load("loan_model.pkl")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        income = int(request.form['income'])
        age = int(request.form['age'])
        loan_amount = int(request.form['loan_amount'])
        credit_score = int(request.form['credit_score'])
        employment_years = int(request.form['employment_years'])

        data = np.array([[income, age, loan_amount, credit_score, employment_years]])
        result = model.predict(data)

        if result[0] == 1:
            prediction = "Loan Approved ✅"
        else:
            prediction = "Loan Rejected ❌"

        return render_template("index.html", prediction=prediction)

    except:
        return render_template("index.html", prediction="Invalid Input!")

if __name__ == "__main__":
    app.run(debug=True)