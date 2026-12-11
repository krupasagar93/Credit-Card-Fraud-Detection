
from flask import Flask, render_template, request
import pandas as pd
import joblib

# Initialize Flask
app = Flask(__name__)

# Load trained ML pipeline
model = joblib.load("models/fraud_detection_model.pkl")
scaler =joblib.load("models/robust_scaler.pkl")


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    probability = None

    if request.method == "POST":

        # Get transaction details
        transaction = {
            "Time": float(request.form["Time"]),
            "Amount": float(request.form["Amount"])
        }

        # Get PCA features V1 to V28
        for i in range(1, 29):
            transaction[f"V{i}"] = float(
                request.form[f"V{i}"]
            )

        # Maintain original dataset column order
        columns = (
            ["Time"]
            + [f"V{i}" for i in range(1, 29)]
            + ["Amount"]
        )

        input_data = pd.DataFrame(
            [transaction],
            columns=columns
        )

        
        # Scale only Amount and Time
        scaled_data = input_data.copy()

        scaled_data[["Amount", "Time"]] = scaler.transform(
        scaled_data[["Amount", "Time"]]
)

        # Predict transaction
        prediction = int(model.predict(scaled_data)[0])

        probability = model.predict_proba(scaled_data)[0][1] * 100
        

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability
    )


if __name__ == "__main__":
    app.run(debug=True)

