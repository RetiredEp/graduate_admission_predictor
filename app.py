from flask import Flask, request, render_template
import joblib
import pandas as pd

# Load the trained model and the scaler it was trained with
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Get user input, in the same column order used for training
    data = request.form
    values = [[int(data["GRE"]), int(data["TOEFL"]), int(data["University Rating"]),
               float(data["SOP"]), float(data["LOR"]), float(data["CGPA"]), int(data["Research"])]]
    features = pd.DataFrame(values, columns=scaler.feature_names_in_)

    # Standardize inputs the same way as in training, then predict
    prediction = model.predict(scaler.transform(features))[0]

    # The model predicts a 0-1 fraction; convert to a percentage
    prediction_percentage = round(prediction * 100, 2)

    return render_template("results.html", prediction=prediction_percentage)

import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))  # Use PORT if available, else default to 5000
    app.run(host="0.0.0.0", port=port)
