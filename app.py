import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib

app = Flask(__name__)
CORS(app)

# Load model
model = joblib.load("fraud_model.pkl")

# Load dataset
data = pd.read_csv("creditcard.csv")

@app.route("/")
def home():
    return "🚀 Fraud Detection API Running"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        req = request.get_json()

        amount = float(req["Amount"])
        time = float(req["Time"])

        # Pick random row
        sample = data.sample(1).copy()

        # Replace user inputs
        sample["Amount"] = amount
        sample["Time"] = time

        # Remove target
        X = sample.drop("Class", axis=1)

        prediction = model.predict(X)[0]
        probability = model.predict_proba(X)[0][1]

        return jsonify({
            "prediction": int(prediction),
            "fraud_probability": round(float(probability), 4),
            "message": "Fraud Detected!" if prediction == 1 else "Not Fraud"
        })

    except Exception as e:
        return jsonify({"error": str(e)})

# 🔴 THIS WAS MISSING
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
